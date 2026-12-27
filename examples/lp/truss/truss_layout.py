# %% [markdown]
# # Designing the Lightest Truss
# Where should the bars of a bracket go? Fix its left edge to a wall, hang a load
# on its right, and ask for the least material that carries it. Dorn, Gomory and
# Greenberg (1964) turned this into a linear program: draw a grid of joints, allow
# a bar between every pair of them, and let the LP decide which bars to build.
#
# This example does it in two ways. First it solves one large LP on a fine grid,
# and uses the duals to prove how close the design is to the best one. Then it
# takes a coarse grid and moves the joints too, by gradient descent through the
# LP's optimal value. The joints' positions appear in the constraint matrix, and
# `jl.make_optimal_value` differentiates with respect to that as well.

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
from scipy.optimize import linprog

import jaddle.jaddle_linear as jl
import jaddle.jaddle_optimisers as jo

jo.configure_jax("float64")

# %% [markdown]
# ## The Ground Structure
# The joints form a grid on a 3 × 2 rectangle. Those on the left edge are held by
# the wall. A unit load pulls down on the middle of the right edge. The possible
# bars join every pair of joints, except pairs that are both on the wall.
#
# On a fixed grid, a bar that passes through another joint is the same as two
# shorter bars end to end, so it can be left out. That stops being true once the
# joints move, so the second part keeps those bars.
width, height = 3.0, 2.0
tolerance = dict(
    primal_feasibility_tolerance=1e-6,
    dual_feasibility_tolerance=1e-6,
    dual_gap_tolerance=1e-6,
)


class GroundStructure:
    def __init__(self, nx, ny, skip_overlaps):
        i, j = (g.ravel() for g in np.mgrid[:nx, :ny])
        self.joints = np.column_stack([i * width / (nx - 1), j * height / (ny - 1)])
        self.on_wall = i == 0
        self.loaded = int(np.flatnonzero((i == nx - 1) & (j == ny // 2))[0])

        start, end = np.triu_indices(len(i), 1)
        keep = ~(self.on_wall[start] & self.on_wall[end])
        if skip_overlaps:
            keep &= np.gcd(i[start] - i[end], j[start] - j[end]) == 1
        self.start, self.end = start[keep], end[keep]
        self.num_bars = len(self.start)

        # One force balance per free joint and direction. `row[joint, axis]` is
        # its row number, or -1 at the wall, which takes whatever force it gets.
        row = np.full((len(i), 2), -1)
        row[~self.on_wall] = np.arange(2 * np.sum(~self.on_wall)).reshape(-1, 2)
        self.num_rows = int(row.max()) + 1
        self.load = np.zeros(self.num_rows)
        self.load[row[self.loaded, 1]] = -1.0

        # The matrix's nonzeros: each bar pulls its start towards its end, and
        # its end towards its start.
        rows = np.concatenate([row[self.start], row[self.end]])
        self.bar, self.axis = np.nonzero(rows >= 0)
        self.rows = rows[self.bar, self.axis]
        self.sign = np.where(self.bar < self.num_bars, 1.0, -1.0)
        self.bar = self.bar % self.num_bars

    def geometry(self, joints, xp=np):
        """The bars' lengths, and the nonzeros of the balance matrix."""
        along = joints[self.end] - joints[self.start]
        # The tiny constant keeps the gradient finite if two joints meet.
        length = xp.sqrt(xp.sum(along**2, axis=1) + 1e-16)
        return length, self.sign * along[self.bar, self.axis] / length[self.bar]


# %% [markdown]
# ## The Linear Program
# Each bar has a tension `t` or a compression `s`. Its thickness must be
# proportional to its force, so with a unit strength its material is its length
# times its force. The forces have to balance at every free joint:
#
#     minimise    sum_i length[i] * (t[i] + s[i])
#     subject to  B (t - s) = -load
#                 t, s >= 0
#
# Row by row, `B` holds the bars' directions at each joint.


def truss_lp(ground, joints, xp=np):
    length, values = ground.geometry(joints, xp)
    m = ground.num_bars
    indices = np.column_stack(
        [np.tile(ground.rows, 2), np.concatenate([ground.bar, ground.bar + m])]
    )
    shape = (ground.num_rows, 2 * m)
    values = xp.concatenate([values, -values])
    if xp is np:
        A_eq = sp.csc_matrix((values, indices.T), shape=shape)
    else:
        A_eq = jsp.BCOO((values, jnp.asarray(indices)), shape=shape)
    return jl.LP(
        c=xp.concatenate([length, length]),
        A_eq=A_eq,
        b_eq=-ground.load,
        A_ineq=sp.csc_matrix((0, 2 * m)),
        b_ineq=np.zeros(0),
        lower_bounds=np.zeros(2 * m),
        upper_bounds=np.full(2 * m, np.inf),
    )


# %% [markdown]
# ## A Fine Grid
# The grid is smaller on a CPU, to keep the run short.
on_gpu = jax.default_backend() == "gpu"
fine = GroundStructure(*((37, 25) if on_gpu else (25, 17)), skip_overlaps=True)
start_time = time.perf_counter()
result = jl.solve(truss_lp(fine, fine.joints), max_seconds=300, **tolerance)
seconds = time.perf_counter() - start_time
print(
    f"Fine grid: {len(fine.joints)} joints, {fine.num_bars:,} possible bars, "
    f"{result['stop_reason']} in {seconds:.1f} s"
)

# %% [markdown]
# ## Proving It
# A first-order solver stops at a tolerance, but here both its solutions can be
# turned into exact ones, which bracket the best weight.
#
# - **The truss.** The solver's forces balance to about 1e-6. The smallest change
#   to them that restores the balance (in least squares) gives a truss that
#   carries the load, so its weight is an upper bound.
# - **The proof.** The duals `u` are a small movement of the joints. If no bar is
#   stretched or shortened by more than its length, `|Bᵀu| <= length`, then no
#   truss on this grid is lighter than the work `|load · u|` the load does.
#   Dividing `u` by the largest strain makes that true exactly.


def certify(ground, joints, solution):
    length, values = ground.geometry(joints)
    B = sp.csr_matrix(
        (values, (ground.rows, ground.bar)), shape=(ground.num_rows, ground.num_bars)
    )
    tension, compression = np.split(np.asarray(solution.primal), 2)
    force = tension - compression
    imbalance = B @ force + ground.load
    force = force - B.T @ np.linalg.solve((B @ B.T).toarray(), imbalance)
    movement = np.asarray(solution.dual_eq)[: ground.num_rows]
    strain = np.max(np.abs(B.T @ movement) / length)
    return force, length @ np.abs(force), abs(ground.load @ movement) / strain


fine_force, fine_weight, fine_bound = certify(fine, fine.joints, result["solution"])
print(f"  weight {fine_weight:.5f}, and no truss on this grid is below {fine_bound:.5f}")
assert fine_bound <= fine_weight * (1 + 1e-9)
assert fine_weight - fine_bound < 1e-4 * fine_weight

# %% [markdown]
# ## Moving the Joints
# A coarse grid gives a much simpler truss, but a heavier one, because its joints
# are in the wrong places. So let them move. The weight of the best truss is now a
# function of the joints' positions, with an LP inside it.
#
# The positions set the bars' lengths (the cost) and directions (the matrix). The
# gradient of an LP's optimal value with respect to a matrix entry is the row's
# dual times the column's primal, so one solve gives the gradient with respect
# to every joint, and JAX carries it back from the matrix to the positions.
# Joints on the wall slide up and down it, and the loaded joint stays put.
#
# The weight is not convex in the positions, so this finds a good layout and not
# a provably best one. The certificate below holds for the final joints only.
coarse = GroundStructure(7, 5, skip_overlaps=False)
best_weight = jl.make_optimal_value(
    lambda joints: truss_lp(coarse, joints, xp=jnp),
    return_solution=True,
    max_epochs=400,
    **tolerance,
)
weight_and_gradient = jax.jit(jax.value_and_grad(best_weight, has_aux=True))

can_move = np.ones_like(coarse.joints)
can_move[coarse.on_wall, 0] = 0.0
can_move[coarse.loaded] = 0.0
num_steps = 100
optimiser = optax.adam(optax.cosine_decay_schedule(0.03, num_steps))
joints = jnp.asarray(coarse.joints)
opt_state = optimiser.init(joints)

history = []  # (weight, joints, solution) at each step
start_time = time.perf_counter()
for step in range(num_steps + 1):
    (weight, solve_result), gradient = weight_and_gradient(joints)
    history.append((float(weight), np.asarray(joints), solve_result.solution))
    updates, opt_state = optimiser.update(gradient * can_move, opt_state)
    joints = jnp.clip(
        joints + updates * can_move, jnp.zeros(2), jnp.array([width, height])
    )
seconds = time.perf_counter() - start_time

# %%
_, best_joints, best_solution = min(history, key=lambda entry: entry[0])
_, first_weight, _ = certify(coarse, coarse.joints, history[0][2])
coarse_force, coarse_weight, coarse_bound = certify(coarse, best_joints, best_solution)
print(
    f"Coarse grid: {len(coarse.joints)} joints, {coarse.num_bars} possible bars, "
    f"{num_steps + 1} solves in {seconds:.1f} s"
)
print(f"  joints on the grid:  weight {first_weight:.5f}")
print(f"  joints moved:        weight {coarse_weight:.5f} (bound {coarse_bound:.5f})")
print(f"  {100 * (coarse_weight / fine_weight - 1):.2f}% heavier than the fine grid's")

final_lp = truss_lp(coarse, best_joints)
highs = linprog(final_lp.c, A_eq=final_lp.A_eq, b_eq=final_lp.b_eq, method="highs")
print(f"  HiGHS at the moved joints:  {highs.fun:.5f}")
assert abs(highs.fun - coarse_weight) < 1e-4 * coarse_weight
assert coarse_weight < first_weight

# %% [markdown]
# ## Draw the Trusses
# Tension is blue and compression is red, and a bar's thickness on the page grows
# with its force. The animation shows the joints moving, with the weight below.
tension_colour, compression_colour = "#2a6fbb", "#c8452f"


def bars(ground, joints, force):
    """Line segments, widths and colours of the bars that carry any force."""
    used = np.abs(force) > 1e-3
    segments = np.stack([joints[ground.start], joints[ground.end]], axis=1)[used]
    colours = np.where(force[used] > 0, tension_colour, compression_colour)
    return segments, 3.0 * np.sqrt(np.abs(force[used])), colours


def set_up(axes, ground):
    axes.plot([0, 0], [-0.1, height + 0.1], color="0.3", linewidth=5)
    x, y = ground.joints[ground.loaded]
    axes.annotate(
        "",
        xy=(x, y - 0.45),
        xytext=(x, y),
        arrowprops=dict(arrowstyle="-|>", color="0.1", linewidth=2),
    )
    axes.set_xlim(-0.1, width + 0.15)
    axes.set_ylim(-0.15, height + 0.15)
    axes.set_aspect("equal")
    axes.axis("off")


def draw_truss(axes, ground, joints, force, title):
    set_up(axes, ground)
    segments, widths, colours = bars(ground, joints, force)
    axes.add_collection(
        LineCollection(segments, linewidths=widths, colors=colours, capstyle="round")
    )
    axes.set_title(f"{title}, {len(segments)} bars used")


figure, (left, right) = plt.subplots(1, 2, figsize=(13, 5.4), layout="constrained")
draw_truss(
    left,
    fine,
    fine.joints,
    fine_force,
    f"{len(fine.joints)} fixed joints: weight {fine_weight:.3f}",
)
draw_truss(
    right,
    coarse,
    best_joints,
    coarse_force,
    f"{len(coarse.joints)} joints, moved: weight {coarse_weight:.3f}",
)

# %%
movie, (top, bottom) = plt.subplots(
    2, 1, figsize=(6.5, 6), height_ratios=[4, 1], layout="constrained"
)
set_up(top, coarse)
lines = top.add_collection(LineCollection([], capstyle="round"))
dots = top.scatter([], [], s=10, color="0.55", zorder=0)
weights = np.array([entry[0] for entry in history])
bottom.plot(weights, color="0.8")
(trace,) = bottom.plot([], [], color="0.1")
bottom.axhline(fine_weight, color="0.5", linestyle=":", linewidth=1)
bottom.set_xlabel("Gradient step")
bottom.set_ylabel("Weight")
bottom.set_title("Dotted: the fine grid's truss", fontsize=9, loc="right")
hold = 20  # frames to rest on the final truss


def draw(frame):
    step = min(frame, num_steps)
    weight, joints, solution = history[step]
    tension, compression = np.split(np.asarray(solution.primal), 2)
    segments, widths, colours = bars(coarse, joints, tension - compression)
    lines.set_segments(segments)
    lines.set_linewidths(widths)
    lines.set_color(colours)
    dots.set_offsets(joints)
    trace.set_data(np.arange(step + 1), weights[: step + 1])
    top.set_title(f"Step {step}: weight {weight:.3f}")


animation = FuncAnimation(movie, draw, frames=num_steps + 1 + hold)
# Saved next to where the script runs; matplotlib writes GIFs with Pillow.
animation.save("truss_layout.gif", writer=PillowWriter(fps=15), dpi=80)
print("Wrote truss_layout.gif")
plt.show()

# %%
