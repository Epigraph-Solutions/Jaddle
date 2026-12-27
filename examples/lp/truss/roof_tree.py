# %% [markdown]
# # Growing a Tree to Hold Up a Roof
# A square roof stands on four feet, close together under its middle. What is the
# lightest steel frame that carries it? The LP of `truss_layout.py` has an answer:
# hundreds of thin bars. It leaves something out. A long thin bar in compression
# bows sideways and buckles, and it takes a lot more steel to stop that.
#
# One thick strut is far better at not buckling than many thin ones that share its
# load, so it pays to gather loads together on the way down: twigs join into
# branches, and branches into trunks. Steel now grows with the *square root* of the
# force, which is not linear, so this example solves a sequence of LPs, each fitted
# to the design before it. Gradient descent moves the joints at the same time.
#
# This is a sketch of a layout and not a finished design. It leaves out the frame's
# own weight (3% of the snow), connections, the roof's own stiffness, and safety
# factors beyond a low allowable stress.

# %%
import os

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
# The checks at the end use small matrices, which more threads only slow down.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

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
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb
from scipy.optimize import linprog

import jaddle.jaddle_linear as jl
import jaddle.jaddle_optimisers as jo

jo.configure_jax("float64")

# %% [markdown]
# ## Steel
# Lengths are in metres, forces in kilonewtons (about 100 kg), bars' cross-sections
# in square centimetres and weights in kilograms.
#
# A bar of length `l` with a compression `s` needs `s / strength` against crushing.
# Against buckling, Euler's formula for a tube with walls a tenth of its radius asks
# for `slender * l * sqrt(s)`. The sum of the two is safe against both together, by
# Rankine's formula.
strength = 20.0  # kN per square centimetre
elastic_modulus = 21_000.0  # kN per square centimetre
steel = 0.785  # kg per metre, for each square centimetre
slender = 100 / np.sqrt(np.pi**2 * elastic_modulus * 0.8)
thinnest = 0.07  # square centimetres: a 3 mm wire


def tolerance(value):
    return dict(
        primal_feasibility_tolerance=value,
        dual_feasibility_tolerance=value,
        dual_gap_tolerance=value,
    )


# %% [markdown]
# ## Joints and Bars
# The roof is 8 m by 8 m and 6 m up, and rests on a grid of 6 by 6 joints. Below it
# are three layers of 4 by 4 joints that can move, and four feet that cannot. A bar
# may join any two joints up to 3 m apart and two layers apart.
#
# The square has eight symmetries. The bars that they swap form a *kind*, and share
# one size. So whatever one load case asks of the frame, the frame can also do for
# the same load turned or mirrored.
roof_height = 6.0


def layer(joints_per_side, half_width, z):
    side = np.linspace(-half_width, half_width, joints_per_side)
    return np.array([[x, y, z] for x in side for y in side])


layers = [
    layer(2, 0.6, 0.0),
    layer(4, 1.0, 0.27 * roof_height),
    layer(4, 2.0, 0.52 * roof_height),
    layer(4, 3.0, 0.77 * roof_height),
    layer(6, 4.0, roof_height),
]
start_joints = np.vstack(layers)
layer_of = np.repeat(np.arange(5), [len(points) for points in layers])
num_feet, num_free = len(layers[0]), len(start_joints) - len(layers[0])
can_move = ((layer_of > 0) & (layer_of < 4)).astype(float)[:, None]

quarter_turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
symmetries = [
    np.linalg.matrix_power(quarter_turn, turns) @ np.diag([1.0, mirror, 1.0])
    for turns in range(4)
    for mirror in (1.0, -1.0)
]
# Where each symmetry sends each joint.
goes_to = np.array(
    [
        np.argmin(
            np.linalg.norm((start_joints @ m.T)[:, None] - start_joints, axis=2), axis=1
        )
        for m in symmetries
    ]
)


class Bars:
    """A set of bars, and where they go in the LP."""

    def __init__(self, start, end, kind):
        self.start, self.end = start, end
        self.kind = np.unique(kind, return_inverse=True)[1]
        self.num_bars, self.num_kinds = len(start), self.kind.max() + 1

        # Both ends of every bar that are not on a foot. A bar pulls its start
        # towards its end, and its end towards its start.
        joint = np.concatenate([start, end])
        free = joint >= num_feet
        self.joint = joint[free] - num_feet
        self.bar = np.tile(np.arange(self.num_bars), 2)[free]
        self.sign = np.repeat([1.0, -1.0], self.num_bars)[free]
        self.rows = (3 * self.joint[:, None] + np.arange(3)).ravel()
        self.columns = np.repeat(self.bar, 3)

    def keep(self, chosen):
        return Bars(self.start[chosen], self.end[chosen], self.kind[chosen])

    def geometry(self, joints, xp=np):
        """The bars' lengths, and the nonzeros of the force balance."""
        along = joints[self.end] - joints[self.start]
        # The tiny constant keeps the gradient finite if two joints meet.
        length = xp.sqrt(xp.sum(along**2, axis=1) + 1e-9)
        direction = along / length[:, None]
        return length, (self.sign[:, None] * direction[self.bar]).ravel()

    def largest_of_kind(self, values):
        largest = np.zeros(self.num_kinds)
        np.maximum.at(largest, self.kind, values)
        return largest


start, end = np.triu_indices(len(start_joints), 1)
apart = np.linalg.norm(start_joints[start] - start_joints[end], axis=1)
layers_apart = layer_of[end] - layer_of[start]
allowed = (apart < 3.0) & (layers_apart <= 2) & (layer_of[end] > 0)
allowed &= (layers_apart > 0) | (apart < np.where(layer_of[start] == 4, 1.9, 2.2))
start, end = start[allowed], end[allowed]
# A kind is named after the first of the bars that the symmetries turn it into.
images = np.sort(np.stack([goes_to[:, start], goes_to[:, end]]), axis=0)
every_bar = Bars(start, end, np.min(images[0] * len(start_joints) + images[1], axis=0))

# %% [markdown]
# ## Loads
# There are five load cases: snow all over the roof, snow on one half, a side wind
# with no snow, and two that keep the frame steady. In those, every bar also pushes
# its joints with 2% of its largest force, in a random direction that differs from
# joint to joint, and then in the opposite direction, on top of the full snow.
#
# `twisted_truss.py` made those pushes proportional to forces that the LP was still
# choosing. With this many bars that leaves a way out: the LP can choose forces whose
# pushes happen to cancel, and leave out the bracing. Here the pushes come from the
# design before, so the LP cannot bargain with them.
roof_weight, snow, wind = 32.0, 128.0, 10.0  # kN in all
push = 0.02
num_cases = 5

on_roof = layer_of == 4
x, y, _ = start_joints.T
share = np.where(np.abs(x) > 3.9, 0.5, 1.0) * np.where(np.abs(y) > 3.9, 0.5, 1.0)
share = np.where(on_roof, share, 0.0)  # a joint on the edge carries half as much
share /= share.sum()
fixed_loads = np.zeros((num_cases, len(start_joints), 3))
fixed_loads[:, :, 2] = -(roof_weight + snow) * share
fixed_loads[1, :, 2] = -(roof_weight + snow * (x > 0)) * share
fixed_loads[2, :, 2] = -roof_weight * share
fixed_loads[2, :, 0] = wind * share
fixed_loads = fixed_loads[:, num_feet:].reshape(num_cases, -1)

push_direction = np.random.default_rng(0).normal(size=(num_free, 3))
push_direction /= np.linalg.norm(push_direction, axis=1, keepdims=True)


def all_loads(bars, largest_force):
    """The loads in each case, given the largest force in each bar."""
    at_joint = jax.ops.segment_sum(largest_force[bars.bar], bars.joint, num_free)
    pushes = (push * at_joint[:, None] * push_direction).ravel()
    signs = np.array([0.0, 0.0, 0.0, 1.0, -1.0])[:, None]
    return fixed_loads + signs * pushes


# %% [markdown]
# ## A Sequence of LPs
# Each kind of bar has a size `a` for its largest force, and a largest compression
# `p`. In load case `k` each bar has a tension `t_k` or a compression `s_k`:
#
#     minimise    sum_i steel * length[i] * (a + slender * length[i] * sqrt(p))
#     subject to  B (t_k - s_k) = -load_k                  for every case k
#                 t_k + s_k <= strength * a,  s_k <= p     for every case k
#                 a, p, t_k, s_k >= 0
#
# The square root is not linear, so replace it by its tangent at the last design's
# `p`. A tangent to a square root lies above it, so the LP's weight is never less
# than the true one. The two agree at the last design. So with the joints and loads
# held still, each LP's design is at least as light as the one before. Kinds of bar
# with a small `p` get a steep tangent, and are soon given up: this is what makes
# the branches join.
#
# The problem is not convex, so this finds a good design and not a provably best one.


def constraints(bars):
    """The inequalities, which do not depend on the joints or the last design."""
    m, one = bars.num_bars, sp.identity(bars.num_bars)
    of_kind = sp.csr_matrix((np.ones(m), (np.arange(m), bars.kind)))
    stack = sp.kron(np.ones((num_cases, 1)), of_kind)
    either = sp.kron(sp.identity(num_cases), sp.hstack([one, one]))
    squeeze = sp.kron(sp.identity(num_cases), sp.hstack([0 * one, one]))
    return sp.bmat(
        [[-strength * stack, None, either], [None, -stack, squeeze]], format="csc"
    )


def make_frame_lp(bars):
    m, kinds = bars.num_bars, bars.num_kinds
    A_ineq = constraints(bars)
    num_rows, num_columns = 3 * num_free * num_cases, 2 * kinds + 2 * num_cases * m
    indices = np.vstack(
        [
            np.column_stack(
                [
                    bars.rows + 3 * num_free * k,
                    bars.columns + 2 * kinds + (2 * k + side) * m,
                ]
            )
            for k in range(num_cases)
            for side in (0, 1)
        ]
    )

    def frame_lp(design):
        """The next LP, from the joints, the last `a` and `p`, and a softening
        that keeps the tangent at `p = 0` from being vertical."""
        joints, size, squeeze, softening = design
        length, pull = bars.geometry(joints, jnp)
        crushing = steel * jax.ops.segment_sum(length, bars.kind, kinds)
        buckling = steel * slender * jax.ops.segment_sum(length**2, bars.kind, kinds)
        tangent = 0.5 / jnp.sqrt(squeeze + softening)
        values = jnp.concatenate([pull, -pull] * num_cases)
        return jl.LP(
            c=jnp.concatenate(
                [crushing, buckling * tangent, jnp.zeros(2 * num_cases * m)]
            ),
            A_eq=jsp.BCOO(
                (values, jnp.asarray(indices)), shape=(num_rows, num_columns)
            ),
            b_eq=-all_loads(bars, strength * size[bars.kind]).ravel(),
            A_ineq=A_ineq,
            b_ineq=np.zeros(A_ineq.shape[0]),
            lower_bounds=np.zeros(num_columns),
            upper_bounds=np.full(num_columns, np.inf),
        )

    return frame_lp


def read_design(bars, solution):
    kinds = bars.num_kinds
    primal = jnp.maximum(solution.primal, 0.0)
    return primal[:kinds], primal[kinds : 2 * kinds]


def section(bars, joints, size, squeeze, xp=np):
    """Each bar's cross-section, against crushing and buckling."""
    length, _ = bars.geometry(joints, xp)
    # The tiny constant keeps the gradient finite.
    return size[bars.kind] + slender * length * xp.sqrt(squeeze[bars.kind] + 1e-9)


def frame_weight(bars, joints, area, xp=np):
    return steel * xp.sum(bars.geometry(joints, xp)[0] * area)


# %% [markdown]
# ## Growing the Tree
# Each step fits the LP to the last design, runs the solver for a few epochs from
# where it left off, and moves the joints a little. As in `bridge_layout.py`, the
# gradient is that of the Lagrangian with the solution held still, here with the true
# weight in place of the LP's. It is averaged over the eight symmetries.
frame_lp = make_frame_lp(every_bar)
first_solve = jax.jit(jl.make_solver(frame_lp, max_epochs=60, **tolerance(1e-3)))
few_epochs = jax.jit(jl.make_solver(frame_lp, max_epochs=5, **tolerance(1e-5)))


@jax.jit
def joint_gradient(design, solution):
    def lagrangian(joints):
        lp = frame_lp((joints, *design[1:]))
        area = section(every_bar, joints, *read_design(every_bar, solution), jnp)
        imbalance = lp.A_eq @ solution.primal - lp.b_eq
        dual = solution.dual_eq[: len(lp.b_eq)]
        return frame_weight(every_bar, joints, area, jnp) + dual @ imbalance

    gradient = jax.grad(lagrangian)(design[0])
    turned = [gradient[to] @ m for m, to in zip(symmetries, goes_to)]
    return sum(turned) / len(symmetries) * can_move


num_steps, settle = 80, 10  # the joints stay put for the first few steps
optimiser = optax.adam(optax.cosine_decay_schedule(0.05, num_steps))
kinds = every_bar.num_kinds
design = (jnp.asarray(start_joints), jnp.full(kinds, 0.3), jnp.full(kinds, 10.0), 1.0)
opt_state = optimiser.init(design[0])

history = []  # (weight, joints, cross-sections, forces under full snow)
start_time = time.perf_counter()
solution = first_solve(design).solution
for step in range(num_steps + 1):
    joints, (size, squeeze) = design[0], read_design(every_bar, solution)
    area = section(every_bar, np.asarray(joints), np.asarray(size), np.asarray(squeeze))
    snowed = np.asarray(solution.primal)[2 * kinds :].reshape(-1, every_bar.num_bars)
    history.append(
        (
            frame_weight(every_bar, np.asarray(joints), area),
            np.asarray(joints),
            area,
            snowed[0] - snowed[1],
        )
    )
    if step == num_steps:
        break
    gradient = joint_gradient(design, solution)
    updates, opt_state = optimiser.update(gradient, opt_state)
    if step >= settle:
        joints = joints + updates * can_move
        z = jnp.clip(joints[:, 2], 0.3, roof_height - 0.3)
        joints = joints.at[:, 2].set(jnp.where(can_move[:, 0] > 0, z, joints[:, 2]))
    design = (joints, size, squeeze, max(0.93**step, 0.03))
    solution = few_epochs(design, solution).solution
seconds = time.perf_counter() - start_time
print(
    f"{every_bar.num_bars} possible bars of {kinds} kinds, "
    f"{num_steps} steps in {seconds:.1f} s: {history[0][0]:.0f} kg to "
    f"{history[-1][0]:.0f} kg"
)

# %% [markdown]
# ## Making It Exact
# Drop the bars that are not used, hold the joints still, and solve the last few LPs
# properly. Then correct the forces to balance exactly, as in the other examples, and
# work out the cross-sections from those. The correction is shared out in proportion
# to the bars' sizes, so that a thin bar is not handed a large force.


def finish(bars, joints, size, squeeze, ignore_buckling=False):
    """Solve for fixed joints. Returns the exact forces, the bars' cross-sections
    and the last LP with the solver's weight for it."""
    make_lp = make_frame_lp(bars)
    solve = jax.jit(jl.make_solver(make_lp, max_epochs=100, **tolerance(1e-5)))
    solution = None
    for _ in range(1 if ignore_buckling else 5):
        design = (jnp.asarray(joints), jnp.asarray(size), jnp.asarray(squeeze), 0.02)
        solution = solve(design, solution).solution if solution else solve(design)[0]
        size, squeeze = read_design(bars, solution)
    lp = make_lp(design)

    _, pull = bars.geometry(joints)
    B = np.zeros((3 * num_free, bars.num_bars))
    B[bars.rows, bars.columns] = pull
    primal = np.asarray(solution.primal)
    parts = primal[2 * bars.num_kinds :].reshape(num_cases, 2, -1)
    force = parts[:, 0] - parts[:, 1]
    room = np.asarray(size)[bars.kind] + 1e-3
    correction = room[:, None] * (B.T @ np.linalg.pinv((B * room) @ B.T, rcond=1e-13))
    loads = -np.asarray(lp.b_eq).reshape(num_cases, -1)
    for _ in range(2):
        force = force - (force @ B.T + loads) @ correction.T
    assert np.abs(force @ B.T + loads).max() < 1e-8

    size = bars.largest_of_kind(np.abs(force).max(axis=0) / strength)
    squeeze = bars.largest_of_kind(np.maximum(-force, 0).max(axis=0))
    return force, section(bars, joints, size, squeeze), lp, float(lp.c @ primal)


_, joints, area, _ = history[-1]


def in_use(area):
    return every_bar.largest_of_kind(area)[every_bar.kind] > 1e-4 * area.max()


used = in_use(area)
bars = every_bar.keep(used)
kept = np.unique(every_bar.kind[used])
tree_force, tree_area, lp, lp_weight = finish(
    bars, joints, np.asarray(size)[kept], np.asarray(squeeze)[kept]
)
tree_weight = frame_weight(bars, joints, tree_area)
print(f"The tree: {bars.num_bars} bars, {tree_weight:.0f} kg")

A_eq = sp.csc_matrix((lp.A_eq.data, np.asarray(lp.A_eq.indices).T), lp.A_eq.shape)
highs = linprog(
    lp.c, lp.A_ineq, lp.b_ineq, A_eq, np.asarray(lp.b_eq), method="highs-ipm"
)
print(f"  its last LP: {lp_weight:.3f}, and HiGHS finds {highs.fun:.3f}")
assert abs(highs.fun - lp_weight) < 1e-3 * highs.fun

# %% [markdown]
# For comparison, here is the frame that an LP picks when it knows nothing about
# buckling, on the joints that the tree started from. It looks far lighter on paper,
# until each of its bars gets the steel it needs not to buckle.
no_push = np.zeros(kinds)
paper_force, paper_area, _, _ = finish(
    every_bar, start_joints, no_push, np.full(kinds, 1e9), ignore_buckling=True
)
largest = every_bar.largest_of_kind(np.abs(paper_force).max(axis=0) / strength)
on_paper = frame_weight(every_bar, start_joints, largest[every_bar.kind])
paper_weight = frame_weight(every_bar, start_joints, paper_area)
print(f"Ignoring buckling: {on_paper:.0f} kg on paper, {paper_weight:.0f} kg with it")
assert tree_weight < 0.9 * paper_weight

# %% [markdown]
# ## Will It Stand Up?
# The LP may share the load between bars in any way that balances. Steel is not so
# obliging: each bar takes a share that depends on how stiff it is. So the last check
# works out the forces that a real frame would have, and makes a bar thicker or
# thinner until every bar can carry its own, in every load case. No bar is thinner
# than a 3 mm wire. This is the only step that is not an LP.
#
# Then it finds the *load factor*, as in `twisted_truss.py`: how many times each load
# it takes to buckle the frame as a whole. The buckling of single bars is already in
# their cross-sections.


class RealFrame:
    def __init__(self, bars, joints):
        self.bars, self.joints = bars, joints
        self.length, pull = bars.geometry(joints)
        self.balance = np.zeros((3 * num_free, bars.num_bars))
        self.balance[bars.rows, bars.columns] = pull
        # Leave out the joints that no bar uses.
        used = np.unique(bars.joint)
        self.rows = (3 * used[:, None] + np.arange(3)).ravel()
        self.balance = self.balance[self.rows]

    def stiffness(self, area):
        """In kN per metre."""
        return (self.balance * (elastic_modulus * area / self.length)) @ self.balance.T

    def forces(self, area):
        factor = scipy.linalg.cho_factor(self.stiffness(area))

        def respond(loads):
            movement = scipy.linalg.cho_solve(factor, loads[:, self.rows].T)
            stretch = (self.balance.T @ movement).T
            return -elastic_modulus * area / self.length * stretch

        largest = np.abs(respond(fixed_loads)).max(axis=0)
        return respond(np.asarray(all_loads(self.bars, largest)))

    def needed(self, force):
        squeeze = np.maximum(-force, 0.0)
        area = np.abs(force) / strength
        area = area + slender * self.length * np.sqrt(squeeze)
        return self.bars.largest_of_kind(area.max(axis=0))[self.bars.kind]

    def resize(self, area, max_rounds=100):
        """Returns the cross-sections, the forces, and the most any bar is used."""
        area = np.maximum(area, thinnest)
        for _ in range(max_rounds):
            used = self.needed(self.forces(area)) / area
            if used.max() < 1.001:
                break
            area = np.maximum(area * np.maximum(used, 0.3) ** 0.7, thinnest)
        area = 1.001 * area
        force = self.forces(area)
        return area, force, np.max(self.needed(force) / area)

    def load_factor(self, area, force):
        start, end = self.bars.start, self.bars.end
        along = (self.joints[end] - self.joints[start]) / self.length[:, None]
        sideways = np.eye(3) - along[:, :, None] * along[:, None, :]
        blocks = (force / self.length)[:, None, None] * sideways
        count = num_feet + num_free
        loss = np.zeros((count, count, 3, 3))
        np.add.at(loss, (start, start), -blocks)
        np.add.at(loss, (end, end), -blocks)
        np.add.at(loss, (start, end), blocks)
        np.add.at(loss, (end, start), blocks)
        loss = loss[num_feet:, num_feet:].transpose(0, 2, 1, 3)
        loss = loss.reshape(3 * num_free, -1)[np.ix_(self.rows, self.rows)]
        # This fails if the frame has a way to move freely.
        worst = scipy.linalg.eigh(loss, self.stiffness(area), eigvals_only=True)[-1]
        return 1 / worst


# %% [markdown]
# A bar that is hardly needed still takes a share of the load, and then needs steel to
# carry it. So take kinds of bar out, thinnest first, as long as the frame that is
# left has no way to move freely. Resize it now and then on the way, and keep the
# lightest.


def is_firm(frame):
    return np.linalg.eigvalsh(frame.balance @ frame.balance.T)[0] > 1e-3


def tidy(bars, joints, area, check_every=6):
    """The lightest real frame found: its bars, cross-sections and forces."""
    thickness = bars.largest_of_kind(area)
    kept, best, removed = np.ones(bars.num_kinds, dtype=bool), None, 0
    # The last entry has nothing to remove, and weighs the frame that is left.
    for kind in [*np.argsort(thickness), None]:
        if kind is not None:
            fewer = kept.copy()
            fewer[kind] = False
            if not is_firm(RealFrame(bars.keep(fewer[bars.kind]), joints)):
                continue
            kept, removed = fewer, removed + 1
            if removed % check_every:
                continue
        chosen = kept[bars.kind]
        frame = RealFrame(bars.keep(chosen), joints)
        real_area, force, most_used = frame.resize(area[chosen])
        area = area.copy()
        area[chosen] = real_area  # a head start for the next one
        weight = frame_weight(frame.bars, joints, real_area)
        if most_used < 1.002 and (best is None or weight < best[0]):
            best = weight, frame, real_area, force
    return best


real_weight, frame, real_area, real_force = tidy(bars, joints, tree_area)
factors = [frame.load_factor(real_area, force) for force in real_force]
print(f"The tree in real steel: {frame.bars.num_bars} bars, {real_weight:.0f} kg")
names = ["full snow", "half snow", "wind", "pushes", "pushes back"]
for name, factor in zip(names, factors):
    print(f"  {name}: buckles at {factor:.0f} x the load")
assert min(factors) > 2

# %% [markdown]
# The frame that ignored buckling gets the same treatment, with the same pushes. Many
# frames are equally light on paper, and which one the solver finds differs from run
# to run, so this weight does too.
paper_real_weight, paper_frame, _, _ = tidy(every_bar, start_joints, paper_area)
print(
    f"The frame that ignored buckling, in real steel: {paper_frame.bars.num_bars} "
    f"bars, {paper_real_weight:.0f} kg"
)
assert real_weight < paper_real_weight

# %% [markdown]
# ## Draw Them
# Compression is red and tension is blue, under full snow. A bar's thickness on the
# page grows with its cross-section, and bars at the back are paler.
red, blue = np.array(to_rgb("#c8452f")), np.array(to_rgb("#2a6fbb"))
corners = 4.0 * np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
corners[:, 2] = roof_height


def look(points, turn, tilt=0.12):
    """Positions on the page and depths, seen from the side and a little below."""
    x, y, z = points.T
    across = x * np.cos(turn) - y * np.sin(turn)
    away = x * np.sin(turn) + y * np.cos(turn)
    return np.column_stack([across, z * np.cos(tilt) - away * np.sin(tilt)]), away


def draw_frame(artists, bars, joints, area, force, turn):
    lines, roof = artists
    page, away = look(joints, turn)
    depth = (away[bars.start] + away[bars.end]) / 2
    used = np.flatnonzero(area > 0.02)
    used = used[np.argsort(-depth[used])]
    fade = np.clip(0.35 + 0.1 * depth[used], 0.0, 0.7)[:, None]
    colours = np.where(force[used, None] > 0, blue, red)
    lines.set_segments(np.stack([page[bars.start], page[bars.end]], axis=1)[used])
    lines.set_linewidths(1.5 * np.sqrt(area[used]))
    lines.set_color((1 - fade) * colours + fade)
    roof.set_verts([look(corners, turn)[0]])


def set_up(axes):
    axes.plot([-3, 3], [-0.12, -0.12], color="0.5", linewidth=3)
    axes.set_xlim(-6, 6)
    axes.set_ylim(-0.6, 7.2)
    axes.set_aspect("equal")
    axes.axis("off")
    lines = axes.add_collection(LineCollection([], capstyle="round"))
    roof = PolyCollection([], facecolor="0.6", edgecolor="0.4", alpha=0.35, zorder=3)
    return lines, axes.add_collection(roof)


figure, panels = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
draw_frame(
    set_up(panels[0]), every_bar, start_joints, paper_area, paper_force[0], turn=0.35
)
panels[0].set_title(
    f"Ignoring buckling: {on_paper:.0f} kg on paper, {paper_real_weight:.0f} to stand"
)
draw_frame(set_up(panels[1]), bars, joints, tree_area, tree_force[0], turn=0.35)
panels[1].set_title(f"The tree the LPs grow: {tree_weight:.0f} kg")
draw_frame(set_up(panels[2]), frame.bars, joints, real_area, real_force[0], turn=0.35)
panels[2].set_title(f"The tree in real steel: {real_weight:.0f} kg to stand")

# %% [markdown]
# The animation walks around the frame while the tree grows.
movie, axes = plt.subplots(figsize=(7, 4.8), layout="constrained")
artists = set_up(axes)
steps = [*range(0, num_steps + 1, 2), *[num_steps] * 30]


def draw(frame_number):
    step = steps[frame_number]
    weight, positions, area, force = history[step]
    draw_frame(artists, every_bar, positions, area, force, 0.35 + 0.04 * frame_number)
    axes.set_title(f"Step {step}: {weight:.0f} kg")


animation = FuncAnimation(movie, draw, frames=len(steps))
# Saved next to where the script runs; matplotlib writes GIFs with Pillow.
animation.save("roof_tree.gif", writer=PillowWriter(fps=12), dpi=65)
print("Wrote roof_tree.gif")
plt.show()

# %%
