    # %% [markdown]
# # The Lightest Truss for a Twist
# `truss_layout.py` finds the lightest truss that carries a load on a flat page.
# This example works in 3D and twists: one ring of joints is held still, and
# another, above it, is turned about the axis between them. What is the lightest
# truss that joins the two?
#
# The obvious answer is a tube. In 1904 Michell gave a better one: a ball, wrapped
# in spirals that cross at right angles. Here an LP picks the bars, and gradient
# descent through the LP moves the joints, starting from a tube. Nothing tells it
# about balls. Michell's proof also gives a weight that no truss can beat.
#
# The lightest ball has a flaw: it balances the twist and nothing else, and folds
# up at the slightest nudge. The last part makes it stand up to nudges as well,
# with a second LP, and checks both balls for buckling.

# %%
import os

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
import scipy.linalg
import scipy.sparse as sp
from jax.experimental import sparse as jsp
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from scipy.optimize import linprog

import jaddle.jaddle_linear as jl
import jaddle.jaddle_optimisers as jo

jo.configure_jax("float64")

# %% [markdown]
# ## Rings of Joints
# The joints form nine rings of sixteen. The end rings have radius 1 and are 4.6
# apart. The bottom one is held, and a twist of 1 is shared out over the top one.
#
# The twist looks the same from every side, so the truss can too: whatever truss
# is best, the average of its sixteen rotations is as light and carries the twist.
# So bars come in *kinds*, one for each pair of rings and each offset around them,
# and the sixteen bars of a kind are rotations of each other.
around, num_rings, height = 16, 9, 4.6
tolerance = dict(
    primal_feasibility_tolerance=1e-6,
    dual_feasibility_tolerance=1e-6,
    dual_gap_tolerance=1e-6,
)


def place_joints(profile, xp=np):
    """All the joints, from each ring's radius and height."""
    angle = 2 * np.pi * np.arange(around) / around
    radius, z = profile[:, :1], profile[:, 1:]
    rings = [radius * np.cos(angle), radius * np.sin(angle), z * np.ones(around)]
    return xp.stack(rings, axis=-1).reshape(-1, 3)


class Bars:
    """Every bar between joints up to so many rings and places apart."""

    def __init__(self, ring_reach=num_rings, place_reach=around):
        half = around // 2
        low, high, offset = (
            g.ravel() for g in np.mgrid[:num_rings, :num_rings, -half:half]
        )
        keep = (low < high) | ((low == high) & (offset > 0))
        keep &= (high - low <= ring_reach) & (np.abs(offset) <= place_reach)
        low, high, offset = (g[keep, None] for g in (low, high, offset))
        place = np.arange(around)
        self.start = (low * around + place).ravel()
        self.end = (high * around + (place + offset) % around).ravel()
        self.num_kinds, self.num_bars = len(low), len(self.start)
        self.kind = np.repeat(np.arange(self.num_kinds), around)

        # Both ends of every bar that are not on the held ring. A bar pulls its
        # start towards its end, and its end towards its start.
        joint = np.concatenate([self.start, self.end])
        free = joint >= around
        self.joint = joint[free]
        self.bar = np.tile(np.arange(self.num_bars), 2)[free]
        self.sign = np.repeat([1.0, -1.0], self.num_bars)[free]

        # The same for the first joint of each ring only, with a column for each
        # kind of bar. A bar within a ring has both ends there, so entries that
        # land in the same place are added together: `entry_of` says where.
        self.first = np.flatnonzero(self.joint % around == 0)
        rows = 3 * (self.joint[self.first] // around - 1)[:, None] + np.arange(3)
        columns = self.kind[self.bar[self.first], None]
        entries, self.entry_of = np.unique(
            (rows * self.num_kinds + columns).ravel(), return_inverse=True
        )
        self.entries = np.column_stack(np.divmod(entries, self.num_kinds))

    def geometry(self, joints, xp=np):
        """The bars' lengths and directions."""
        along = joints[self.end] - joints[self.start]
        # The tiny constant keeps the gradient finite if two joints meet.
        length = xp.sqrt(xp.sum(along**2, axis=1) + 1e-12)
        return length, along / length[:, None]

    def balance(self, joints):
        """The force balance: three rows for each joint that is not held."""
        _, direction = self.geometry(joints)
        rows = 3 * (self.joint - around)[:, None] + np.arange(3)
        columns = np.repeat(self.bar, 3)
        values = self.sign[:, None] * direction[self.bar]
        shape = (3 * around * (num_rings - 1), self.num_bars)
        return sp.csr_matrix((values.ravel(), (rows.ravel(), columns)), shape=shape)


# %% [markdown]
# ## The Linear Program
# As in `truss_layout.py`, each bar has a tension `t` or a compression `s`, and
# needs material in proportion to its length times its force:
#
#     minimise    sum_i length[i] * (t[i] + s[i])
#     subject to  B (t - s) = -load
#                 t, s >= 0
#
# With one force per kind of bar, the balance at one joint of a ring is the
# balance at all of them. For all 10,224 bars, 384 rows and 20,448 columns become
# 24 and 1,278.
twist_on_sector = np.zeros(3 * (num_rings - 1))
twist_on_sector[-2] = 1 / around  # sideways, on the top ring


def twist_lp(bars, profile, xp=np):
    length, direction = bars.geometry(place_joints(profile, xp), xp)
    values = bars.sign[bars.first, None] * direction[bars.bar[bars.first]]
    if xp is np:
        values = np.bincount(bars.entry_of, weights=values.ravel())
    else:
        values = jax.ops.segment_sum(
            values.ravel(), bars.entry_of, num_segments=len(bars.entries)
        )
    kinds = bars.num_kinds
    indices = np.vstack([bars.entries, bars.entries + [0, kinds]])
    shape = (len(twist_on_sector), 2 * kinds)
    values = xp.concatenate([values, -values])
    if xp is np:
        A_eq = sp.csc_matrix((values, indices.T), shape=shape)
    else:
        A_eq = jsp.BCOO((values, jnp.asarray(indices)), shape=shape)
    material = around * length[::around]
    return jl.LP(
        c=xp.concatenate([material, material]),
        A_eq=A_eq,
        b_eq=-twist_on_sector,
        A_ineq=sp.csc_matrix((0, 2 * kinds)),
        b_ineq=np.zeros(0),
        lower_bounds=np.zeros(2 * kinds),
        upper_bounds=np.full(2 * kinds, np.inf),
    )


# %% [markdown]
# ## A Weight That No Truss Can Beat
# The duals of a truss LP are a small movement of the joints that stretches or
# shortens no bar by more than its length. No truss is then lighter than the work
# the load does. Michell found such a movement of *all of space*: turn each point
# about the axis by `2 arcsinh(z / r)`, where `r` is its distance from the axis.
# It strains every line by at most 1, so the bound holds for every truss, with any
# number of joints anywhere. The twist's work is the turn between the two rings.
michell_weight = 4 * np.arcsinh(height / 2)


def michell_movement(points):
    x, y, z = points.T
    turn = 2 * np.arcsinh(z / np.hypot(x, y))
    return turn[:, None] * np.column_stack([-y, x, np.zeros_like(x)])


# Check the claim on a million random lines.
ends = np.random.default_rng(0).uniform(-4, 4, (2, 1_000_000, 3))
along = ends[1] - ends[0]
moved = michell_movement(ends[1]) - michell_movement(ends[0])
strain = np.abs(np.sum(along * moved, axis=1)) / np.sum(along**2, axis=1)
assert strain.max() <= 1 + 1e-9
print(f"No truss at all is lighter than {michell_weight:.4f}")

# %% [markdown]
# ## From a Tube to a Ball
# Start with a tube, and move the rings between the two ends in and out, and up and
# down. `jl.make_optimal_value` solves the LP and gives the gradient of the best
# weight with respect to the rings, through the bars' lengths and directions. The
# gradient is averaged with its mirror image, to keep the top and bottom alike.
#
# While the rings move, bars only join a ring to itself and its neighbours. With
# longer bars allowed, a ring can be passed over: once no bar uses it, it has no
# gradient, and is left behind. Every bar is allowed again at the end.
neighbours, every_bar = Bars(ring_reach=1), Bars()
tube = np.column_stack(
    [np.ones(num_rings), np.linspace(-height / 2, height / 2, num_rings)]
)
best_weight = jl.make_optimal_value(
    lambda profile: twist_lp(neighbours, profile, xp=jnp),
    return_solution=True,
    max_epochs=100,
    **tolerance,
)
weight_and_gradient = jax.jit(jax.value_and_grad(best_weight, has_aux=True))

can_move = np.ones((num_rings, 1))
can_move[[0, -1]] = 0.0
num_steps = 100
optimiser = optax.adam(optax.cosine_decay_schedule(0.06, num_steps))
profile = jnp.asarray(tube)
opt_state = optimiser.init(profile)

history = []  # (weight, profile, solution) at each step
start_time = time.perf_counter()
for step in range(num_steps + 1):
    (weight, solve_result), gradient = weight_and_gradient(profile)
    history.append((float(weight), np.asarray(profile), solve_result.solution))
    gradient = (gradient + gradient[::-1] * jnp.array([1.0, -1.0])) / 2
    updates, opt_state = optimiser.update(gradient * can_move, opt_state)
    profile = profile + updates * can_move
seconds = time.perf_counter() - start_time


# %% [markdown]
# As in `truss_layout.py`, the solver's forces are corrected to balance exactly, so
# the weights below are those of real trusses, and rescaled duals bound the best
# weight for the same joints.


def solve_twist(profile):
    """With every bar: the force in each, the weight, and its lower bound."""
    lp = twist_lp(every_bar, profile)
    solution = jl.solve(lp, max_seconds=60, **tolerance)["solution"]
    kinds = every_bar.num_kinds
    A, material = lp.A_eq[:, :kinds].toarray(), lp.c[:kinds]
    tension, compression = np.split(np.asarray(solution.primal), 2)
    force = tension - compression
    force = force - np.linalg.pinv(A) @ (A @ force + twist_on_sector)
    movement = np.asarray(solution.dual_eq)[: len(twist_on_sector)]
    strain = np.max(np.abs(A.T @ movement) / material)
    weight = material @ np.abs(force)
    bound = abs(twist_on_sector @ movement) / strain
    return force[every_bar.kind], weight, bound


_, ball, _ = min(history, key=lambda entry: entry[0])
tube_force, tube_weight, tube_bound = solve_twist(tube)
ball_force, ball_weight, ball_bound = solve_twist(ball)
print(f"{num_steps + 1} solves in {seconds:.1f} s")
print(f"With all {every_bar.num_bars:,} possible bars:")
print(f"  tube:         weight {tube_weight:.4f} (bound {tube_bound:.4f})")
print(f"  rings moved:  weight {ball_weight:.4f} (bound {ball_bound:.4f})")
print(f"  {100 * (ball_weight / michell_weight - 1):.1f}% above Michell's bound")
distance = np.hypot(*ball.T)
print(f"  joints are {distance.min():.2f} to {distance.max():.2f} from the centre")

lp = twist_lp(every_bar, ball)
highs = linprog(lp.c, A_eq=lp.A_eq, b_eq=lp.b_eq, method="highs")
print(f"  HiGHS for the moved rings:  {highs.fun:.4f}")
assert abs(highs.fun - ball_weight) < 1e-4 * ball_weight
assert ball_bound <= ball_weight * (1 + 1e-9)
assert michell_weight < ball_weight < 1.05 * michell_weight < tube_weight

# %% [markdown]
# ## Will It Stand Up?
# A truss buckles when its joints can move sideways and let the compressed bars
# shorten. A bar's stiffness against stretching is `stiffness * size / length`,
# where the size is the force it can carry, and steel is about 1000 times stiffer
# than it is strong. Compression takes stiffness away from sideways movements, and
# the *load factor* is how many times the design twist it takes to use it all up.
#
# This is about the whole truss. It does not cover a single bar that bows between
# its joints, which depends on the shape of the bar's cross-section.
stiffness = 1000.0


def check_buckling(bars, joints, size, force):
    """The number of ways to move the joints freely, and the load factor."""
    used = np.flatnonzero(size > 1e-3 * size.max())
    length, direction = bars.geometry(joints)
    B = bars.balance(joints)[:, used]
    stiff = (B @ sp.diags(stiffness * size[used] / length[used]) @ B.T).toarray()

    sideways = np.eye(3) - direction[used, :, None] * direction[used, None, :]
    blocks = (force[used] / length[used])[:, None, None] * sideways
    start, end = bars.start[used], bars.end[used]
    loss = np.zeros((len(joints), len(joints), 3, 3))
    np.add.at(loss, (start, start), -blocks)
    np.add.at(loss, (end, end), -blocks)
    np.add.at(loss, (start, end), blocks)
    np.add.at(loss, (end, start), blocks)
    loss = loss[around:, around:].transpose(0, 2, 1, 3).reshape(stiff.shape)

    values = np.linalg.eigvalsh(stiff)
    # The tiny extra stiffness lets the solver accept a truss that has none.
    stiff += 1e-10 * values[-1] * np.eye(len(stiff))
    worst = scipy.linalg.eigh(loss, stiff, eigvals_only=True)[-1]
    return int(np.sum(values < 1e-8 * values[-1])), 1 / worst


# %% [markdown]
# ## A Ball That Stands Up to Nudges
# To make it stable, let each compressed bar push its joints sideways, with 2% of
# its force, and make the truss carry that too. This keeps the problem an LP,
# because the pushes are proportional to the forces it is choosing.
#
# Which way should they push? A floppy truss gives way in certain directions and
# not in others, so push every joint in a *random* direction, which is all but
# certain to have a part in any direction that gives way. There are three load
# cases: the twist alone, with the pushes, and with the pushes reversed. Each
# kind of bar has one size, so the ball stands up to the rotations of these
# pushes as well.
#
#     minimise    sum_i length[i] * size[kind of i]
#     subject to  B (t_k - s_k) + push_k(s_0) = -load     for each case k
#                 t_k + s_k <= size[kind]                 for each case k
#                 size, t_k, s_k >= 0
#
# The pushes differ from joint to joint, so this LP needs every bar and not just
# one sector. To keep it small, bars reach at most two rings and places.
push = 0.02
short_bars = Bars(ring_reach=2, place_reach=2)
ball_joints = place_joints(ball)
B = short_bars.balance(ball_joints)
length, _ = short_bars.geometry(ball_joints)
num_free, m = B.shape[0] // 3, short_bars.num_bars

angle = 2 * np.pi * np.arange(around) / around
twist = np.zeros((num_free, 3))
twist[-around:, 0], twist[-around:, 1] = -np.sin(angle), np.cos(angle)
twist = twist.ravel() / around

way = np.random.default_rng(0).normal(size=(num_free, 3))
way /= np.linalg.norm(way, axis=1, keepdims=True)
# Adds up the compression at each joint, and turns it into a push.
at_joint = sp.csr_matrix(
    (np.ones(len(short_bars.bar)), (short_bars.joint - around, short_bars.bar)),
    shape=(num_free, m),
)
spread = sp.csr_matrix(
    (push * way.ravel(), (np.arange(3 * num_free), np.repeat(np.arange(num_free), 3)))
)
pushes = [None, spread @ at_joint, -spread @ at_joint]
num_cases = len(pushes)


def nudge_lp():
    kinds = short_bars.num_kinds
    blocks = [[None] * (1 + 2 * num_cases) for _ in range(num_cases)]
    for k in range(num_cases):
        blocks[k][0] = sp.csr_matrix((3 * num_free, kinds))
        blocks[k][2] = pushes[k]
        blocks[k][2 * k + 1], blocks[k][2 * k + 2] = B, -B
    A_eq = sp.bmat(blocks, format="csc")
    size_of_bar = sp.csr_matrix((np.ones(m), (np.arange(m), short_bars.kind)))
    both = sp.hstack([sp.identity(m), sp.identity(m)])
    forces = sp.kron(sp.identity(num_cases), both)
    sizes = sp.kron(np.ones((num_cases, 1)), size_of_bar)
    num_columns = A_eq.shape[1]
    material = np.bincount(short_bars.kind, weights=length)
    return jl.LP(
        c=np.concatenate([material, np.zeros(2 * num_cases * m)]),
        A_eq=A_eq,
        b_eq=-np.tile(twist, num_cases),
        A_ineq=sp.hstack([-sizes, forces], format="csc"),
        b_ineq=np.zeros(num_cases * m),
        lower_bounds=np.zeros(num_columns),
        upper_bounds=np.full(num_columns, np.inf),
    )


# %% [markdown]
# The solution is made exact as before: balance the twist, work out the pushes, then
# balance those, and give each kind of bar the size its worst case needs. The
# duals bound the best weight for these joints, bars and pushes.


def certify_nudges(lp, solution):
    """The twist's force in each bar, the sizes, the weight and its bound."""
    kinds = short_bars.num_kinds
    primal = np.asarray(solution.primal)[kinds:].reshape(num_cases, 2, m)
    correction = B.T @ np.linalg.inv((B @ B.T).toarray())
    forces = []
    for k in range(num_cases):
        load = twist
        if k > 0:
            load = twist + pushes[k] @ np.maximum(-forces[0], 0.0)
        force = primal[k, 0] - primal[k, 1]
        forces.append(force - correction @ (B @ force + load))
    size = np.zeros(kinds)
    np.maximum.at(size, short_bars.kind, np.abs(forces).max(axis=0))

    movement = np.asarray(solution.dual_eq)
    strain = -(lp.A_eq.T @ movement)[kinds:].reshape(num_cases, 2, m)
    strain = np.maximum(strain.max(axis=1), 0.0).sum(axis=0)
    ratio = np.max(np.bincount(short_bars.kind, weights=strain) / lp.c[:kinds])
    bound = -(lp.b_eq @ movement) / ratio
    return forces[0], size[short_bars.kind], lp.c[:kinds] @ size, bound


lp = nudge_lp()
start_time = time.perf_counter()
result = jl.solve(lp, max_seconds=120, **{name: 1e-5 for name in tolerance})
seconds = time.perf_counter() - start_time
stable_force, stable_size, stable_weight, stable_bound = certify_nudges(
    lp, result["solution"]
)
print(
    f"With nudges: {m:,} possible bars, {len(lp.c):,} variables, "
    f"{result['stop_reason']} in {seconds:.1f} s"
)
print(f"  weight {stable_weight:.4f} (bound {stable_bound:.4f})")
print(f"  {100 * (stable_weight / ball_weight - 1):.1f}% more than without them")
assert stable_bound <= stable_weight * (1 + 1e-9)
assert stable_weight - stable_bound < 1e-2 * stable_weight

# %%
checks = [
    ("Lightest ball", every_bar, np.abs(ball_force), ball_force),
    ("Ball with nudges", short_bars, stable_size, stable_force),
]
factors = []
for name, bars, size, force in checks:
    ways, factor = check_buckling(bars, ball_joints, size, force)
    factors.append(factor)
    print(f"{name}: {ways} ways to fold up freely, buckles at {factor:.2f} x the twist")
assert factors[0] < 1e-3
assert factors[1] > 1

# %% [markdown]
# ## Draw Them
# Tension is blue and compression is red. Grey bars carry little of the twist, and
# are there for the nudges. Bars at the back are paler.
blue, red, grey = (np.array(to_rgb(c)) for c in ("#2a6fbb", "#c8452f", "0.45"))


def draw_bars(lines, bars, joints, size, force, turn, tilt=0.35):
    """Look at the truss from the side, turned about its axis."""
    x, y, z = joints.T
    across = x * np.cos(turn) - y * np.sin(turn)
    away = x * np.sin(turn) + y * np.cos(turn)
    page = np.column_stack([across, z * np.cos(tilt) + away * np.sin(tilt)])
    depth = away * np.cos(tilt) - z * np.sin(tilt)

    used = np.flatnonzero(size > 5e-3 * size.max())
    depth = (depth[bars.start] + depth[bars.end])[used] / 2
    order = np.argsort(-depth)
    used, depth = used[order], depth[order]
    share = np.clip(np.abs(force[used]) / size.max() / 0.3, 0, 1)[:, None]
    colours = np.where(force[used, None] > 0, blue, red)
    colours = share * colours + (1 - share) * grey
    fade = 0.75 * np.clip((depth / np.abs(depth).max() + 0.6) / 1.6, 0, 1)[:, None]
    lines.set_segments(np.stack([page[bars.start], page[bars.end]], axis=1)[used])
    lines.set_linewidths(14 * np.sqrt(size[used]))
    lines.set_color((1 - fade) * colours + fade)


def set_up(axes):
    axes.set_xlim(-3, 3)
    axes.set_ylim(-3, 3)
    axes.set_aspect("equal")
    axes.axis("off")
    return axes.add_collection(LineCollection([], capstyle="round"))


tube_joints = place_joints(tube)
drawings = [
    (f"A tube: {tube_weight:.2f}", every_bar, tube_joints, np.abs(tube_force)),
    (f"Rings moved: {ball_weight:.2f}", every_bar, ball_joints, np.abs(ball_force)),
    (f"Safe from nudges: {stable_weight:.2f}", short_bars, ball_joints, stable_size),
]
figure, panels = plt.subplots(1, 3, figsize=(15, 5.6), layout="constrained")
for axes, drawing, force in zip(
    panels, drawings, [tube_force, ball_force, stable_force]
):
    title, bars, joints, size = drawing
    draw_bars(set_up(axes), bars, joints, size, force, turn=0.1)
    axes.set_title(title)
figure.suptitle(f"No truss at all can be lighter than {michell_weight:.2f}")

# %% [markdown]
# The animation turns the truss while the tube becomes a ball, and then adds the
# bars that make it stable.
movie, axes = plt.subplots(figsize=(5.6, 5.8), layout="constrained")
lines = set_up(axes)
hold = 12  # frames to rest on the lightest ball
steps = [*range(0, num_steps + 1, 4), *[num_steps] * hold]
num_frames = len(steps) + 32


def draw(frame):
    turn = 0.04 * frame
    if frame < len(steps):
        weight, profile, solution = history[steps[frame]]
        tension, compression = np.split(np.asarray(solution.primal), 2)
        force = (tension - compression)[neighbours.kind]
        joints = place_joints(profile)
        draw_bars(lines, neighbours, joints, np.abs(force), force, turn)
        axes.set_title(f"Step {steps[frame]}: weight {weight:.2f}")
    else:
        draw_bars(lines, short_bars, ball_joints, stable_size, stable_force, turn)
        axes.set_title(f"Safe from nudges: weight {stable_weight:.2f}")


animation = FuncAnimation(movie, draw, frames=num_frames)
# Saved next to where the script runs; matplotlib writes GIFs with Pillow.
animation.save("twisted_truss.gif", writer=PillowWriter(fps=12), dpi=65)
print("Wrote twisted_truss.gif")
plt.show()

# %%
