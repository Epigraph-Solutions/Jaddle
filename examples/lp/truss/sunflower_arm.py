# %% [markdown]
# # An Arm That Grows Into a Sunflower
# Fix an arm to a round hub and push its tip sideways. What is the lightest arm?
# In 1904 Michell showed that its bars should follow two families of spirals, which
# cross at right angles like the rows of seeds in a sunflower.
#
# Here the joints start on plain, evenly spaced rings around the hub. An LP picks
# the bars, as in `truss_layout.py`, and gradient descent through the LP moves the
# rings, as in `twisted_truss.py`. The rings end where the spirals need them, and
# the arm's weight within 1% of a limit that no truss can beat.
#
# The same proof covers any number of arms on one hub. Put one at every second
# joint around the rim, and the arms make a whole flower.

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
from scipy.optimize import linprog

import jaddle.jaddle_linear as jl
import jaddle.jaddle_optimisers as jo

jo.configure_jax("float64")

# %% [markdown]
# ## Rings of Joints
# The hub has radius 1 and holds the first ring of joints. The tip of the arm is 8
# from the centre, on the last ring, and carries a sideways load of 1. There are 36
# joints on each ring, and nothing says which of them the arm should use.
around, num_rings, reach = 36, 13, 8.0
num_free = around * (num_rings - 1)  # the joints that are not on the hub
load = np.zeros(2 * num_free)
load[2 * (num_free - around) + 1] = -1.0  # down, on the last ring's first joint
tolerance = dict(
    primal_feasibility_tolerance=1e-6,
    dual_feasibility_tolerance=1e-6,
    dual_gap_tolerance=1e-6,
)


def place_joints(radii, xp=np):
    angle = 2 * np.pi * np.arange(around) / around
    spokes = np.column_stack([np.cos(angle), np.sin(angle)])
    return (radii[:, None, None] * spokes).reshape(-1, 2)


class Bars:
    """Every bar between joints up to so many rings and places apart."""

    def __init__(self, ring_reach, place_reach):
        half = around // 2
        inner, outer, offset = (
            g.ravel() for g in np.mgrid[:num_rings, :num_rings, -half:half]
        )
        keep = (inner < outer) | ((inner == outer) & (offset > 0))
        keep &= (outer - inner <= ring_reach) & (np.abs(offset) <= place_reach)
        keep &= outer > 0  # none along the hub
        inner, outer, offset = (g[keep, None] for g in (inner, outer, offset))
        place = np.arange(around)
        self.start = (inner * around + place).ravel()
        self.end = (outer * around + (place + offset) % around).ravel()
        self.num_bars = len(self.start)

        # Both ends of every bar that are not on the hub. A bar pulls its start
        # towards its end, and its end towards its start.
        joint = np.concatenate([self.start, self.end])
        free = joint >= around
        self.bar = np.tile(np.arange(self.num_bars), 2)[free]
        self.sign = np.repeat([1.0, -1.0], self.num_bars)[free]
        rows = 2 * (joint[free] - around)[:, None] + np.arange(2)
        self.entries = np.column_stack([rows.ravel(), np.repeat(self.bar, 2)])

    def geometry(self, joints, xp=np):
        """The bars' lengths, directions, and the nonzeros of the force balance."""
        along = joints[self.end] - joints[self.start]
        # The tiny constant keeps the gradient finite if two joints meet.
        length = xp.sqrt(xp.sum(along**2, axis=1) + 1e-12)
        direction = along / length[:, None]
        return length, direction, (self.sign[:, None] * direction[self.bar]).ravel()

    def balance(self, joints):
        shape = (2 * num_free, self.num_bars)
        return sp.csr_matrix((self.geometry(joints)[2], self.entries.T), shape=shape)


# %% [markdown]
# ## The Linear Program
# This is the LP of `truss_layout.py`: each bar has a tension `t` or a compression
# `s`, and needs material in proportion to its length times its force.
#
#     minimise    sum_i length[i] * (t[i] + s[i])
#     subject to  B (t - s) = -load
#                 t, s >= 0


def arm_lp(bars, joints, xp=np):
    length, _, values = bars.geometry(joints, xp)
    m = bars.num_bars
    values = xp.concatenate([values, -values])
    indices = np.vstack([bars.entries, bars.entries + [0, m]])
    shape = (2 * num_free, 2 * m)
    if xp is np:
        A_eq = sp.csc_matrix((values, indices.T), shape=shape)
    else:
        A_eq = jsp.BCOO((values, jnp.asarray(indices)), shape=shape)
    return jl.LP(
        c=xp.concatenate([length, length]),
        A_eq=A_eq,
        b_eq=-load,
        A_ineq=sp.csc_matrix((0, 2 * m)),
        b_ineq=np.zeros(0),
        lower_bounds=np.zeros(2 * m),
        upper_bounds=np.full(2 * m, np.inf),
    )


# %% [markdown]
# ## A Weight That No Truss Can Beat
# As in `twisted_truss.py`, a movement of the whole plane that strains no line by
# more than 1 proves a bound for every truss: its weight is at least the work the
# load does. Here the movement turns each point about the centre by `2 log(r)`, and
# leaves the hub alone. The strain is largest at 45 degrees to the spokes, so the
# best bars run that way everywhere, and curves that do are logarithmic spirals.
michell_weight = 2 * reach * np.log(reach)


def michell_movement(points):
    turn = 2 * np.log(np.maximum(np.hypot(*points.T), 1.0))
    return turn[:, None] * np.column_stack([-points[:, 1], points[:, 0]])


# Check the claim on a million random lines.
ends = np.random.default_rng(0).uniform(-10, 10, (2, 1_000_000, 2))
along = ends[1] - ends[0]
moved = michell_movement(ends[1]) - michell_movement(ends[0])
strain = np.abs(np.sum(along * moved, axis=1)) / np.sum(along**2, axis=1)
assert strain.max() <= 1 + 1e-9
print(f"No truss at all is lighter than {michell_weight:.4f}")

# %% [markdown]
# ## Moving the Rings
# `jl.make_optimal_value` solves the LP and gives the gradient of the best weight
# with respect to the rings' radii. They move on a log scale, so that a step is the
# same fraction of a large ring and a small one.
#
# While they move, bars only join a joint to its nearest neighbours. With longer
# bars allowed, a ring can be passed over: once no bar uses it, it has no gradient,
# and is left behind. Longer bars are allowed again at the end.
neighbours = Bars(ring_reach=1, place_reach=1)
best_weight = jl.make_optimal_value(
    lambda log_radii: arm_lp(neighbours, place_joints(jnp.exp(log_radii), jnp), jnp),
    return_solution=True,
    max_epochs=100,
    **tolerance,
)
weight_and_gradient = jax.jit(jax.value_and_grad(best_weight, has_aux=True))

can_move = np.ones(num_rings)
can_move[[0, -1]] = 0.0
num_steps = 60
optimiser = optax.adam(optax.cosine_decay_schedule(0.06, num_steps))
even_radii = np.linspace(1.0, reach, num_rings)
log_radii = jnp.log(even_radii)
opt_state = optimiser.init(log_radii)

history = []  # (weight, radii, solution) at each step
start_time = time.perf_counter()
for step in range(num_steps + 1):
    (weight, solve_result), gradient = weight_and_gradient(log_radii)
    radii = np.exp(np.asarray(log_radii))
    history.append((float(weight), radii, solve_result.solution))
    updates, opt_state = optimiser.update(gradient * can_move, opt_state)
    log_radii = log_radii + updates * can_move
seconds = time.perf_counter() - start_time
print(f"{num_steps + 1} solves in {seconds:.1f} s")

# %% [markdown]
# As in `truss_layout.py`, the solver's forces are corrected to balance exactly, so
# the weights below are those of real trusses, and rescaled duals bound the best
# weight for the same joints and bars.


def certify(bars, joints, solution):
    """The force in each bar, the weight, and its lower bound."""
    length, _, _ = bars.geometry(joints)
    B = bars.balance(joints)
    tension, compression = np.split(np.asarray(solution.primal), 2)
    force = tension - compression
    force = force - B.T @ np.linalg.solve((B @ B.T).toarray(), B @ force + load)
    movement = np.asarray(solution.dual_eq)[: len(load)]
    strain = np.max(np.abs(B.T @ movement) / length)
    return force, length @ np.abs(force), abs(load @ movement) / strain


_, radii, arm_solution = min(history, key=lambda entry: entry[0])
even_joints, joints = place_joints(even_radii), place_joints(radii)
long_bars = Bars(ring_reach=3, place_reach=5)
print(f"With {long_bars.num_bars:,} possible bars, up to 3 rings and 5 places long:")
weights = []
for name, positions in [("even rings", even_joints), ("rings moved", joints)]:
    lp = arm_lp(long_bars, positions)
    solution = jl.solve(lp, max_seconds=120, **tolerance)["solution"]
    _, weight, bound = certify(long_bars, positions, solution)
    highs = linprog(lp.c, A_eq=lp.A_eq, b_eq=lp.b_eq, method="highs")
    weights.append(weight)
    print(f"  {name}: weight {weight:.4f} (bound {bound:.4f}, HiGHS {highs.fun:.4f})")
    assert bound <= weight * (1 + 1e-9)
    assert abs(highs.fun - weight) < 1e-4 * weight
arm_force, arm_weight, _ = certify(neighbours, joints, arm_solution)
print(f"With the {neighbours.num_bars:,} shortest bars only: weight {arm_weight:.4f}")
print(f"  {100 * (arm_weight / michell_weight - 1):.2f}% above Michell's bound")
assert michell_weight < arm_weight < 1.01 * michell_weight < weights[0]
assert arm_weight < weights[1] * 1.001

# %% [markdown]
# A 45 degree spiral grows by a factor `exp(angle)` as it turns by an angle. One
# place around is 10 degrees, so each ring should be 1.19 times the one inside it.
growth = radii[1:] / radii[:-1]
spiral = np.exp(2 * np.pi / around)
print(f"  each ring is {growth.min():.3f} to {growth.max():.3f} x the one inside it")
print(f"  45 degree spirals need {spiral:.3f}")

# %% [markdown]
# ## Will It Stand Up?
# The lightest ball in `twisted_truss.py` folded at the slightest nudge. The same
# check on the arm counts the ways its joints can move freely, and finds how many
# times the load it takes to buckle it. Only joints that the arm uses count.
#
# This is about the arm as a whole, and in its own plane. It does not cover a single
# bar that bows between its joints, or a flat arm that topples sideways, which
# needs some depth or a second arm beside it.
stiffness = 1000.0  # steel is about 1000 times stiffer than it is strong


def check_buckling(bars, joints, force):
    """The number of ways to move the joints freely, and the load factor."""
    used = np.flatnonzero(np.abs(force) > 1e-3 * np.abs(force).max())
    length, direction, _ = bars.geometry(joints)
    length, direction, force = length[used], direction[used], force[used]
    start, end = bars.start[used], bars.end[used]
    B = bars.balance(joints)[:, used]
    stiff = (B @ sp.diags(stiffness * np.abs(force) / length) @ B.T).toarray()

    sideways = np.eye(2) - direction[:, :, None] * direction[:, None, :]
    blocks = (force / length)[:, None, None] * sideways
    loss = np.zeros((len(joints), len(joints), 2, 2))
    np.add.at(loss, (start, start), -blocks)
    np.add.at(loss, (end, end), -blocks)
    np.add.at(loss, (start, end), blocks)
    np.add.at(loss, (end, start), blocks)
    loss = loss[around:, around:].transpose(0, 2, 1, 3).reshape(stiff.shape)

    joints_used = np.unique(np.concatenate([start, end]))
    joints_used = joints_used[joints_used >= around] - around
    rows = (2 * joints_used[:, None] + np.arange(2)).ravel()
    stiff, loss = stiff[np.ix_(rows, rows)], loss[np.ix_(rows, rows)]
    values = np.linalg.eigvalsh(stiff)
    # The tiny extra stiffness lets the solver accept a truss that has none.
    stiff += 1e-10 * values[-1] * np.eye(len(stiff))
    worst = scipy.linalg.eigh(loss, stiff, eigvals_only=True)[-1]
    return len(used), int(np.sum(values < 1e-8 * values[-1])), 1 / worst


for name, sense in [("Pushed down", 1), ("Pushed up", -1)]:
    num_used, ways, factor = check_buckling(neighbours, joints, sense * arm_force)
    print(
        f"{name}: {num_used} bars, {ways} ways to fold up freely, "
        f"buckles at {factor:.1f} x the load"
    )
    assert ways == 0
    assert factor > 1

# %% [markdown]
# ## The Whole Flower
# Now give every second joint on the rim an arm of its own, 18 in all. The arms
# share their joints, and where two of them share a bar, both stretch it or both
# squeeze it. So their sizes simply add up, and each arm works whether or not the
# others are loaded.
#
# Michell's movement does the same work on every arm's load. So the bound for all 18
# is 18 times the bound for one, and the flower is as close to the best truss for
# its loads as the arm is.
num_arms = around // 2


def flower(arms):
    """The forces in all the bars with this many arms, side by side."""
    # The bars come in sets of 36, each a turn of the one before it.
    one_arm = arm_force.reshape(-1, around)
    return sum(np.roll(one_arm, 2 * k, axis=1) for k in range(arms)).ravel()


length, _, _ = neighbours.geometry(joints)
flower_weight = length @ np.abs(flower(num_arms))
print(
    f"{num_arms} arms: weight {flower_weight:.2f}, and no truss for them is lighter "
    f"than {num_arms * michell_weight:.2f}"
)
assert abs(flower_weight - num_arms * arm_weight) < 1e-3 * flower_weight

# %% [markdown]
# ## Draw Them
# Tension is blue and compression is red, and a bar's thickness on the page grows
# with its force.
tension_colour, compression_colour = "#2a6fbb", "#c8452f"


def draw_bars(lines, bars, joints, force):
    used = np.flatnonzero(np.abs(force) > 1e-3)
    ends = np.stack([joints[bars.start], joints[bars.end]], axis=1)
    lines.set_segments(ends[used])
    lines.set_linewidths(2.0 * np.sqrt(np.abs(force[used])))
    lines.set_color(np.where(force[used] > 0, tension_colour, compression_colour))


def set_up(axes):
    axes.add_patch(plt.Circle((0, 0), 1.0, color="0.25"))
    axes.set_xlim(-8.6, 8.6)
    axes.set_ylim(-8.6, 8.6)
    axes.set_aspect("equal")
    axes.axis("off")
    return axes.add_collection(LineCollection([], capstyle="round"))


first_weight, _, first_solution = history[0]
first_force, _, _ = certify(neighbours, even_joints, first_solution)
figure, panels = plt.subplots(1, 3, figsize=(15, 5.6), layout="constrained")
for axes, title, positions, force in zip(
    panels,
    [
        f"Even rings: {first_weight:.2f}",
        f"Rings moved: {arm_weight:.2f} (limit {michell_weight:.2f})",
        f"{num_arms} arms: {flower_weight:.1f} (limit {num_arms * michell_weight:.1f})",
    ],
    [even_joints, joints, joints],
    [first_force, arm_force, flower(num_arms)],
):
    draw_bars(set_up(axes), neighbours, positions, force)
    axes.set_title(title)
for axes in panels[:2]:
    axes.set_xlim(-2.4, 9.0)
    axes.set_ylim(-5.7, 5.7)
    axes.annotate(
        "",
        xy=(reach, -2.2),
        xytext=(reach, 0),
        arrowprops=dict(arrowstyle="-|>", color="0.1", linewidth=2),
    )

# %% [markdown]
# The animation moves the rings, and then adds the arms one by one.
movie, axes = plt.subplots(figsize=(5.8, 6.1), layout="constrained")
lines = set_up(axes)
hold = 10  # frames to rest on the finished arm, and on the flower
steps = [*range(0, num_steps + 1, 2), *[num_steps] * hold]
arms = [*np.repeat(np.arange(2, num_arms + 1), 2), *[num_arms] * 2 * hold]


def draw(frame):
    if frame < len(steps):
        weight, ring_radii, solution = history[steps[frame]]
        tension, compression = np.split(np.asarray(solution.primal), 2)
        positions = place_joints(ring_radii)
        draw_bars(lines, neighbours, positions, tension - compression)
        axes.set_title(f"Step {steps[frame]}: weight {weight:.2f}")
    else:
        count = arms[frame - len(steps)]
        draw_bars(lines, neighbours, joints, flower(count))
        axes.set_title(f"{count} arms")


animation = FuncAnimation(movie, draw, frames=len(steps) + len(arms))
# Saved next to where the script runs; matplotlib writes GIFs with Pillow.
animation.save("sunflower_arm.gif", writer=PillowWriter(fps=12), dpi=65)
print("Wrote sunflower_arm.gif")
plt.show()

# %%
