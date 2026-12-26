# %% [markdown]
# # Designing a Bridge for Moving Traffic
# `truss_layout.py` finds the lightest truss for one load. A bridge has many: it
# has to stand when it is empty, when it is full, and with a truck anywhere in
# between. A design for one load alone can be balanced on a knife's edge, and
# fall down under a smaller load in the wrong place.
#
# This example designs one side of an 80 m steel bridge, as a linear program with
# a copy of the bar forces for every load case, and one size for each bar that has
# to do for all of them. The steel's own weight is a load as well, and depends on
# the design. The LP's duals prove how close each design is to the best one. Then
# a coarser bridge's joints move, by gradient descent through the LP.
#
# This is a sketch of a layout and not a finished design. It is flat, and leaves
# out wind, fatigue, connections and the buckling of whole parts of the bridge.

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
import scipy.sparse as sp
from jax.experimental import sparse as jsp
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import linprog

import jaddle.jaddle_linear as jl
import jaddle.jaddle_optimisers as jo

jo.configure_jax("float64")

# %% [markdown]
# ## The Bridge and Its Loads
# Lengths are in metres, forces in meganewtons (about 100 tonnes) and weights in
# tonnes. A bar's *size* is the tension it can carry. In compression it carries
# less, a simple allowance for buckling. It is the same for every length: if short
# bars were stronger, the LP would cut a long bar into short ones, end to end,
# which would buckle just the same.
#
# The road runs along the bottom, and hangs from the bridge at a cross-beam every
# 10 m. Nothing may go below it, where the ships are.
span, height = 80.0, 20.0
tension_strength, compression_strength = 200.0, 120.0  # MN per square metre
strength_ratio = tension_strength / compression_strength
steel = 7.85 / tension_strength  # tonnes per metre of a bar of size 1
gravity = 9.81e-3  # MN per tonne

beam_spacing = 10.0
beams = np.arange(beam_spacing, span, beam_spacing)
road_load = 0.25  # MN on each cross-beam, always
truck_load = 0.4  # MN for one truck

# Each row is a load case: how much of a truck stands on each cross-beam.
empty, full = np.zeros((1, len(beams))), np.ones((1, len(beams)))
one_truck = np.eye(len(beams))
empty_or_full = np.vstack([empty, full])
all_cases = np.vstack([empty, full, one_truck])


def truck_at(x):
    """A truck between two cross-beams rests on both, more on the nearer one."""
    return np.maximum(0.0, 1.0 - np.abs(x - beams) / beam_spacing)


# %% [markdown]
# A truck between two cross-beams is a mixture of the two load cases beside it, and
# the same mixture of their bar forces carries it. So a bridge that is safe in
# these few cases is safe with the truck anywhere.
#
# ## The Ground Structure
# As in `truss_layout.py`, the joints form a grid and a bar may join any two. The
# left end is pinned to its support. The right end rests on a roller, which holds
# it up but lets it slide, so the bridge cannot push sideways on the banks.


class GroundStructure:
    def __init__(self, nx, ny, joints_move=False):
        i, j = (g.ravel() for g in np.mgrid[:nx, :ny])
        self.shape = (nx, ny, 2)
        self.joints = np.column_stack([i * span / (nx - 1), j * height / (ny - 1)])
        self.on_road = j == 0

        # A bar through another joint is the same as two shorter bars, until the
        # joints move. Those on the road never do.
        start, end = np.triu_indices(len(i), 1)
        keep = np.gcd(i[start] - i[end], j[start] - j[end]) == 1
        if joints_move:
            keep |= ~(self.on_road[start] & self.on_road[end])
        self.start, self.end = start[keep], end[keep]
        self.num_bars = len(self.start)

        # One force balance per joint and direction, except where a support takes
        # the force. `row[joint, axis]` is its row number, or -1 at a support.
        held = np.zeros((len(i), 2), dtype=bool)
        held[self.on_road & (i == 0)] = True
        held[self.on_road & (i == nx - 1), 1] = True
        row = np.full(held.shape, -1)
        row[~held] = np.arange(np.sum(~held))
        self.num_rows = int(np.sum(~held))
        beam_joints = np.searchsorted(self.joints[self.on_road, 0], beams) * ny
        self.beam_rows = row[beam_joints, 1]

        # The balance matrix's nonzeros: each bar pulls its start towards its end,
        # and its end towards its start. Those in vertical rows also mark where
        # the bar's own weight goes, half to each end.
        rows = np.concatenate([row[self.start], row[self.end]])
        bar, self.axis = np.nonzero(rows >= 0)
        self.rows = rows[bar, self.axis]
        self.sign = np.where(bar < self.num_bars, 1.0, -1.0)
        self.bar = bar % self.num_bars
        self.vertical = self.axis == 1

    def loads(self, trucks):
        """The load on each row, for each load case."""
        loads = np.zeros((len(trucks), self.num_rows))
        loads[:, self.beam_rows] = -(road_load + truck_load * trucks)
        return loads

    def geometry(self, joints, xp=np):
        """The bars' lengths, and the nonzeros of the balance matrix `B` (per unit
        of force) and of the weight matrix `W` (per unit of size)."""
        along = joints[self.end] - joints[self.start]
        # The tiny constant keeps the gradient finite if two joints meet.
        length = xp.sqrt(xp.sum(along**2, axis=1) + 1e-12)
        pull = self.sign * along[self.bar, self.axis] / length[self.bar]
        weight = -0.5 * gravity * steel * length[self.bar[self.vertical]]
        return length, pull, weight

    def matrices(self, joints):
        length, pull, weight = self.geometry(joints)
        shape = (self.num_rows, self.num_bars)
        B = sp.csr_matrix((pull, (self.rows, self.bar)), shape=shape)
        at = (self.rows[self.vertical], self.bar[self.vertical])
        return length, B, sp.csr_matrix((weight, at), shape=shape)


# %% [markdown]
# ## The Linear Program
# In load case `k`, each bar has a tension `t_k` or a compression `s_k`:
#
#     minimise    sum_i steel * length[i] * size[i]
#     subject to  B (t_k - s_k) + W size = -load_k     for every case k
#                 t_k + strength_ratio * s_k <= size   for every case k
#                 size, t_k, s_k >= 0
#
# Without the last inequality this would be a separate truss for each case.


def bridge_lp(ground, joints, trucks, xp=np):
    length, pull, weight = ground.geometry(joints, xp)
    m, num_cases = ground.num_bars, len(trucks)
    rows, columns, values = [], [], []
    for k in range(num_cases):
        first_row, tension = k * ground.num_rows, (2 * k + 1) * m
        rows += [ground.rows, ground.rows, ground.rows[ground.vertical]]
        rows[-3:] = [r + first_row for r in rows[-3:]]
        columns += [ground.bar + tension, ground.bar + tension + m]
        columns += [ground.bar[ground.vertical]]
        values += [pull, -pull, weight]
    indices = np.column_stack([np.concatenate(rows), np.concatenate(columns)])
    values = xp.concatenate(values)
    num_columns = (2 * num_cases + 1) * m
    shape = (num_cases * ground.num_rows, num_columns)
    if xp is np:
        A_eq = sp.csc_matrix((values, indices.T), shape=shape)
    else:
        A_eq = jsp.BCOO((values, jnp.asarray(indices)), shape=shape)

    one = sp.identity(m)
    forces = sp.kron(sp.identity(num_cases), sp.hstack([one, strength_ratio * one]))
    sizes = sp.kron(np.ones((num_cases, 1)), one)
    return jl.LP(
        c=xp.concatenate([steel * length, xp.zeros(2 * num_cases * m)]),
        A_eq=A_eq,
        b_eq=-ground.loads(trucks).ravel(),
        A_ineq=sp.hstack([-sizes, forces], format="csc"),
        b_ineq=np.zeros(num_cases * m),
        lower_bounds=np.zeros(num_columns),
        upper_bounds=np.full(num_columns, np.inf),
    )


# %% [markdown]
# ## Proving It
# As in `truss_layout.py`, the solver's answer is turned into exact bounds.
#
# - **The bridge.** The smallest change to the forces (in least squares) restores
#   the balance in each case, and each bar gets the size its worst case needs.
#   That changes the bridge's own weight, and so the forces, so this is repeated
#   until it settles, which takes a few rounds.
# - **The proof.** The duals `u_k` are a movement of the joints for each case. They
#   prove that no bridge on these joints is lighter than the work the loads do,
#   `sum_k load_k · u_k`, if for each bar the strains summed over the cases, less
#   the work its own weight does, are at most its weight in steel. Dividing all
#   the `u_k` by the largest ratio of the two makes that true exactly.


def size_needed(force):
    return np.maximum(force, -strength_ratio * force)


def certify(ground, joints, trucks, solution):
    """The forces in each case, the bars' sizes, the weight and its lower bound."""
    length, B, W = ground.matrices(joints)
    loads = ground.loads(trucks)
    primal = np.asarray(solution.primal).reshape(-1, ground.num_bars)
    force = primal[1::2] - primal[2::2]
    correction = B.T @ np.linalg.inv((B @ B.T).toarray())
    for _ in range(30):
        size = size_needed(force).max(axis=0)
        force = force - ((B @ force.T).T + loads + W @ size) @ correction.T
    size = size_needed(force).max(axis=0)
    assert np.abs((B @ force.T).T + loads + W @ size).max() < 1e-12

    movement = np.asarray(solution.dual_eq).reshape(loads.shape)
    stretch = -(B.T @ movement.T).T
    strain = np.maximum(stretch, -stretch / strength_ratio).sum(axis=0)
    ratio = np.max((strain - W.T @ movement.sum(axis=0)) / (steel * length))
    return force, size, steel * length @ size, np.sum(loads * movement) / ratio


# %% [markdown]
# ## Two Bridges
# The first bridge is designed for an empty road and for a truck on every
# cross-beam, the heaviest load there is. The second also has to carry one truck
# alone, on each cross-beam in turn. The grid is smaller on a CPU, to keep the run
# short.
tolerance = dict(
    primal_feasibility_tolerance=1e-6,
    dual_feasibility_tolerance=1e-6,
    dual_gap_tolerance=1e-6,
)
on_gpu = jax.default_backend() == "gpu"
fixed = GroundStructure(17 if on_gpu else 9, 5)
designs = {}
for name, trucks in [("Empty or full", empty_or_full), ("Every case", all_cases)]:
    lp = bridge_lp(fixed, fixed.joints, trucks)
    start_time = time.perf_counter()
    result = jl.solve(lp, max_seconds=300, **tolerance)
    seconds = time.perf_counter() - start_time
    designs[name] = certify(fixed, fixed.joints, trucks, result["solution"])
    _, _, weight, bound = designs[name]
    print(
        f"{name}: {fixed.num_bars:,} possible bars, {len(lp.c):,} variables, "
        f"{result['stop_reason']} in {seconds:.1f} s"
    )
    print(f"  weight {weight:.3f} t, and no bridge on this grid is below {bound:.3f} t")
    assert bound <= weight * (1 + 1e-9)
    assert weight - bound < 1e-3 * weight

# %% [markdown]
# ## One Truck Crosses
# How heavy a truck can each bridge carry, at each point of the crossing? With the
# sizes fixed this is a small LP, solved here with HiGHS: find forces that fit the
# bars and carry the road, the steel and as much of a truck as possible. Every bar
# may carry one newton more than its size, because the first bridge is so finely
# balanced that rounding errors would matter. Much more would hide its weakness:
# there are thousands of possible bars, and together they would hold up a truck.
margin = 1e-6


def largest_truck(ground, joints, size, x):
    """The heaviest truck the bridge can carry at `x`, as a multiple of ours."""
    _, B, W = ground.matrices(joints)
    truck = np.zeros((ground.num_rows, 1))
    truck[ground.beam_rows, 0] = -truck_load * truck_at(x)
    room = size + margin
    lower = np.append(-room / strength_ratio, 0.0)
    answer = linprog(
        np.append(np.zeros(ground.num_bars), -1.0),
        A_eq=sp.hstack([B, truck], format="csc"),
        b_eq=-(ground.loads(empty)[0] + W @ size),
        bounds=np.column_stack([lower, np.append(room, np.inf)]),
        method="highs",
    )
    assert answer.status == 0, answer.message
    return -answer.fun


crossing = np.linspace(0, span, 33)[1:-1]
capacity = {
    name: np.array([largest_truck(fixed, fixed.joints, size, x) for x in crossing])
    for name, (_, size, _, _) in designs.items()
}
for name, trucks in capacity.items():
    percent = 100 * trucks.min()
    print(f"{name}: at its weakest point it carries {percent:.1f}% of a truck")
extra = designs["Every case"][2] / designs["Empty or full"][2] - 1
print(f"  The safe bridge has {100 * extra:.2f}% more steel")
assert capacity["Every case"].min() > 0.999
assert capacity["Empty or full"].min() < 0.9

# %% [markdown]
# ## Moving the Joints
# A coarse grid gives a simpler bridge, but a heavier one. So let the joints above
# the road move. They change the bars' lengths, directions and weights in every
# load case, so both the costs and the matrix of the LP depend on them.
#
# `truss_layout.py` solves the LP at every step and lets `jl.make_optimal_value`
# find the gradient. This LP is harder, and an early step has no need of an exact
# answer. So here each step runs the solver for only ten epochs, from where the
# last step left it, and the solver catches up as the joints slow down. The
# gradient of the LP's optimal value is that of its Lagrangian with the primal and
# dual solutions held still, which JAX can take directly.
#
# The loads are the same from left to right, so the gradient is averaged with its
# mirror image, to keep the bridge symmetric.
coarse = GroundStructure(9, 3, joints_move=True)


def coarse_lp(joints):
    return bridge_lp(coarse, joints, all_cases, xp=jnp)


def lagrangian(joints, solution):
    lp = coarse_lp(joints)
    imbalance = lp.A_eq @ solution.primal - lp.b_eq
    # The inequalities do not depend on the joints, so their term is left out.
    return lp.c @ solution.primal + solution.dual_eq @ imbalance


def symmetric(gradient):
    mirrored = gradient.reshape(coarse.shape)[::-1].reshape(-1, 2)
    return (gradient + mirrored * jnp.array([-1.0, 1.0])) / 2


few_epochs = jax.jit(jl.make_solver(coarse_lp, max_epochs=10, **tolerance))
joint_gradient = jax.jit(jax.grad(lagrangian))
can_move = np.where(coarse.on_road[:, None], 0.0, 1.0)
num_steps = 40
optimiser = optax.adam(optax.cosine_decay_schedule(0.8, num_steps))
joints = jnp.asarray(coarse.joints)
opt_state = optimiser.init(joints)

start_time = time.perf_counter()
solution = few_epochs(joints).solution
for step in range(num_steps):
    gradient = symmetric(joint_gradient(joints, solution)) * can_move
    updates, opt_state = optimiser.update(gradient, opt_state)
    joints = jnp.clip(joints + updates, jnp.zeros(2), jnp.array([span, height]))
    solution = few_epochs(joints, solution).solution
moved_joints = np.asarray(joints)
seconds = time.perf_counter() - start_time

# %% [markdown]
# The weights during the descent are only rough, so solve the LP properly for the
# joints it started from and the ones it ended with. The weight is not convex in
# the joints' positions, so the bound holds for these joints only.

# %%
print(
    f"Coarse grid: {len(coarse.joints)} joints, {coarse.num_bars} possible bars, "
    f"{num_steps} steps in {seconds:.1f} s"
)
coarse_weights = []
for name, positions in [("on the grid", coarse.joints), ("moved", moved_joints)]:
    lp = bridge_lp(coarse, positions, all_cases)
    result = jl.solve(lp, max_seconds=300, **tolerance)
    _, coarse_size, weight, bound = certify(
        coarse, positions, all_cases, result["solution"]
    )
    coarse_weights.append(weight)
    print(f"  joints {name}: weight {weight:.3f} t (bound {bound:.3f} t)")
first_weight, coarse_weight = coarse_weights
change = coarse_weight / designs["Every case"][2] - 1
print(f"  {100 * change:+.2f}% against the fixed grid's {len(fixed.joints)} joints")

highs = linprog(
    lp.c,
    A_ub=lp.A_ineq,
    b_ub=lp.b_ineq,
    A_eq=lp.A_eq,
    b_eq=lp.b_eq,
    method="highs-ipm",
)
print(f"  HiGHS at the moved joints:  {highs.fun:.3f} t")
assert abs(highs.fun - coarse_weight) < 1e-3 * coarse_weight
assert coarse_weight < first_weight

# %% [markdown]
# ## Draw the Bridges
# A bar's thickness on the page grows with its size. Below them is the heaviest
# truck that each of the first two can carry as it crosses.


def set_up(axes, title):
    axes.plot([0, span], [0, 0], color="0.75", linewidth=6, zorder=0)
    axes.plot([0, span], [-1.5, -1.5], "^", color="0.3", markersize=10)
    axes.set_xlim(-3, span + 3)
    axes.set_ylim(-3, height + 1.5)
    axes.set_aspect("equal")
    axes.axis("off")
    axes.set_title(title)


def bars(ground, joints, size):
    """Which bars are worth drawing, thickest last, their segments and widths."""
    used = np.argsort(size)[np.sum(size <= 0.01) :]
    segments = np.stack([joints[ground.start], joints[ground.end]], axis=1)[used]
    return used, segments, 3.0 * np.sqrt(size[used])


drawings = [
    (f"{name}: {design[2]:.2f} t", fixed, fixed.joints, design[1])
    for name, design in designs.items()
]
drawings.append(
    (
        f"Every case, joints moved: {coarse_weight:.2f} t",
        coarse,
        moved_joints,
        coarse_size,
    )
)
figure, panels = plt.subplots(4, 1, figsize=(9, 12), layout="constrained")
for axes, (title, ground, joints, size) in zip(panels, drawings):
    used, segments, widths = bars(ground, joints, size)
    set_up(axes, f"{title}, {len(used)} bars")
    axes.add_collection(
        LineCollection(segments, linewidths=widths, colors="0.15", capstyle="round")
    )
for (name, trucks), colour in zip(capacity.items(), ["#c8452f", "#2a6fbb"]):
    panels[3].plot(crossing, trucks, color=colour, label=name)
panels[3].axhline(1.0, color="0.5", linestyle=":", linewidth=1)
panels[3].set_ylim(bottom=0)
panels[3].set_xlabel("Position of the truck (m)")
panels[3].set_ylabel("Heaviest truck it can carry\n(1 = the truck it must carry)")
panels[3].legend()

# %% [markdown]
# The animation drives the truck across the last bridge. Tension is blue and
# compression is red, and the colour is stronger the more of the bar's strength is
# in use.
#
# In the lighter load cases the design LP accepts any forces that fit the bars, even
# two bars side by side that pull against each other. So first find the forces that
# take the least effort in each case, the sum of length times force. A truck between
# two cross-beams then gets the mixture of its two cases' forces. (A few bars that lie
# along each other at the top still differ in sign, as their sizes leave no choice.)


def least_effort(ground, joints, size, load):
    length, B, W = ground.matrices(joints)
    room = size + margin
    answer = linprog(
        np.concatenate([length, length]),
        A_eq=sp.hstack([B, -B], format="csc"),
        b_eq=-(load + W @ size),
        bounds=np.column_stack(
            [np.zeros(2 * len(size)), np.concatenate([room, room / strength_ratio])]
        ),
        method="highs",
    )
    assert answer.status == 0, answer.message
    tension, compression = np.split(answer.x, 2)
    return tension - compression


calm_force = np.array(
    [
        least_effort(coarse, moved_joints, coarse_size, load)
        for load in coarse.loads(all_cases)
    ]
)

# %%
movie, axes = plt.subplots(figsize=(9, 3.4), layout="constrained")
set_up(axes, "Blue: tension, red: compression")
used, segments, widths = bars(coarse, moved_joints, coarse_size)
colours = LinearSegmentedColormap.from_list("force", ["#c8452f", "0.88", "#2a6fbb"])
lines = axes.add_collection(
    LineCollection(segments, linewidths=1.5 * widths, cmap=colours, capstyle="round")
)
lines.set_clim(-1, 1)
(truck,) = axes.plot([], [], "s", color="0.1", markersize=11, zorder=5)
frames = np.linspace(0, span, 81)


def draw(x):
    shares = truck_at(x)
    mixture = np.concatenate([[1 - shares.sum(), 0.0], shares])
    force = mixture @ calm_force
    in_use = np.sign(force) * size_needed(force) / (coarse_size + margin)
    lines.set_array(in_use[used])
    truck.set_data([x], [1.0])


animation = FuncAnimation(movie, draw, frames=frames)
# Saved next to where the script runs; matplotlib writes GIFs with Pillow.
animation.save("bridge_layout.gif", writer=PillowWriter(fps=15), dpi=80)
print("Wrote bridge_layout.gif")
plt.show()

# %%
