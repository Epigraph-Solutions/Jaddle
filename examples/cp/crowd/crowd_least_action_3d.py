# %% [markdown]
# # Pouring a Crowd Into a Heart, in 3D
# `crowd_least_action.py` moves a crowd through a wall and into a heart with the least
# action, on a flat grid. The same convex program works in a room with depth. Only the
# size changes: 2 million variables, for 32 x 32 x 32 cells and 16 steps.
#
# This example solves it with gravity and without, bounds how far each plan can be
# from the best one, and writes `crowd_least_action_3d.html`: an animation that you can
# grab and rotate in a browser. Read the flat example first, as it explains the
# program, the bound and the tracing of the dots.

# %%
import os

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import base64
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import map_coordinates
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import cg

import jaddle.jaddle_convex as jc
import jaddle.jaddle_optimisers as jo
from jaddle.jaddle_basic_types import SaddleState

jo.configure_jax("float64")

# %% [markdown]
# ## The Room
# The room is a cube with sides of length 1. The wall stands across it and has two
# windows. The heart is a glass with no thickness, and is open at the top.
wall_from, wall_to = 7 / 16, 9 / 16  # from x to x
windows = [  # from y to y, and from z to z
    ((6 / 16, 10 / 16), (6 / 16, 8 / 16)),
    ((5 / 16, 11 / 16), (10 / 16, 13 / 16)),
]
ball_centre, ball_radius = np.array([0.2, 0.5, 0.4]), 0.15
heart_centre, heart_size = np.array([13 / 16, 0.5, 0.42]), 0.19
opening = 0.085  # its radius
thin = 0.005  # the thin crowd that keeps the energy finite
limit = 1.0  # nobody may stand closer than at the start


def from_centre(centre, x, y, z):
    return x - centre[0], y - centre[1], z - centre[2]


def in_ball(x, y, z):
    return sum(d**2 for d in from_centre(ball_centre, x, y, z)) < ball_radius**2


def in_heart(x, y, z):
    # The viewer draws the same surface.
    x, y, z = (d / heart_size for d in from_centre(heart_centre, x, y, z))
    return (y**2 + 1.5 * x**2 + z**2 - 1) ** 3 < y**2 * z**3 + 0.1 * x**2 * z**3


def upper_part(array, axis):
    return np.moveaxis(np.moveaxis(array, axis, 0)[1:], 0, axis)


def lower_part(array, axis):
    return np.moveaxis(np.moveaxis(array, axis, 0)[:-1], 0, axis)


class Room:
    def __init__(self, cells, steps):
        self.cells, self.steps = cells, steps
        self.width, self.duration = 1 / cells, 1 / steps
        middle = (np.arange(cells) + 0.5) / cells
        self.places = x, y, z = np.meshgrid(middle, middle, middle, indexing="ij")
        self.open = (x < wall_from) | (x > wall_to)
        for (left, right), (low, high) in windows:
            self.open |= (y > left) & (y < right) & (z > low) & (z < high)
        self.inside = in_heart(x, y, z)
        across, along, _ = from_centre(heart_centre, x, y, z)
        above_opening = (np.hypot(across, along) < opening) & (z > heart_centre[2])

        # The faces across each axis that let people through.
        self.open_faces = []
        for axis in range(3):
            is_open = upper_part(self.open, axis) & lower_part(self.open, axis)
            same_side = upper_part(self.inside, axis) == lower_part(self.inside, axis)
            if axis == 2:
                same_side |= upper_part(above_opening, axis)
            self.open_faces.append(is_open & same_side)
        self.shapes = [(steps - 1, *x.shape)]
        self.shapes += [(steps, *faces.shape) for faces in self.open_faces]
        self.ends = np.cumsum([np.prod(shape) for shape in self.shapes])

    def unpack(self, variables):
        pieces = jnp.split(variables, self.ends[:-1])
        density, *flows = [p.reshape(s) for p, s in zip(pieces, self.shapes)]
        return density, flows

    def crowd(self):
        """The first and the last density, with the same number of people in both."""
        distance = np.sqrt(sum(d**2 for d in from_centre(ball_centre, *self.places)))
        start = np.clip((ball_radius - distance) / self.width + 0.5, 0, 1)
        return start, self.inside * start.sum() / self.inside.sum()


# %% [markdown]
# ## The Convex Program
# As in the flat example, with one more flow.


def on_faces(density):
    middle = (density[1:] + density[:-1]) / 2
    return [
        (middle[:, 1:] + middle[:, :-1]) / 2,
        (middle[:, :, 1:] + middle[:, :, :-1]) / 2,
        (middle[..., 1:] + middle[..., :-1]) / 2,
    ]


def energy(density, flows):
    return sum((f**2 / (d + thin)).sum() for f, d in zip(flows, on_faces(density))) / 2


def lift(room, gravity, density):
    return gravity * (room.places[2] * (density[1:] + density[:-1]) / 2).sum()


def imbalance(room, density, flows, xp=np):
    """The rate at which people appear in each cell. It should be zero."""
    rate = xp.diff(density, axis=0) / room.duration
    for axis, flow in enumerate(flows, start=1):
        edges = [(1, 1) if a == axis else (0, 0) for a in range(4)]
        rate = rate + xp.diff(xp.pad(flow, edges), axis=axis) / room.width
    return rate


def build_program(room, start, end, gravity):
    def with_ends(function):
        def of_variables(variables):
            density, flows = room.unpack(variables)
            first, last = (jnp.asarray(d, density.dtype)[None] for d in (start, end))
            return function(jnp.concatenate([first, density, last]), flows)

        return of_variables

    # Bounds of zero keep the wall empty and close the faces of the walls.
    tops = [np.where(room.open, limit, 0.0)]
    tops += [np.where(faces, np.inf, 0.0) for faces in room.open_faces]
    upper = np.concatenate(
        [np.broadcast_to(top, shape).ravel() for top, shape in zip(tops, room.shapes)]
    )
    lower = -upper
    lower[: room.ends[0]] = 0.0
    return jc.JaddleCP(
        num_variables=len(upper),
        objective=with_ends(lambda d, f: energy(d, f) - lift(room, gravity, d)),
        constraints_eq=with_ends(lambda d, f: imbalance(room, d, f, jnp).ravel()),
        constraints_ineq=lambda variables: jnp.zeros(0, variables.dtype),
        lower_bounds=lower,
        upper_bounds=upper,
    )


# %% [markdown]
# ## The Bound, and an Exact Plan
# Both are those of the flat example. The correction of the flows uses conjugate
# gradients here, since factorising a 3D grid takes much more memory.


def lower_bound(room, start, end, gravity, potential):
    """The bound, and the pressure in each cell between the steps."""
    kinetic = np.zeros_like(potential)
    for axis, faces in enumerate(room.open_faces, start=1):
        share = (np.diff(potential, axis=axis) / room.width * faces) ** 2 / 4
        upper_part(kinetic, axis)[...] += share
        lower_part(kinetic, axis)[...] += share
    rate, height = potential / room.duration, room.places[2]
    price = -np.diff(rate, axis=0) - (kinetic[1:] + kinetic[:-1]) / 2
    price -= gravity * height
    fixed = np.sum((rate[-1] - kinetic[-1] / 2) * end)
    fixed -= np.sum((rate[0] + kinetic[0] / 2) * start) + thin * kinetic.sum()
    fixed -= gravity * np.sum(height * (start + end)) / 2

    prices = np.sort(price[:, room.open], axis=1)
    filled = np.clip(start.sum() - limit * np.arange(prices.shape[1]), 0, limit)
    last_price = prices[:, np.count_nonzero(filled) - 1]
    pressure = np.maximum(last_price[:, None, None, None] - price, 0) * room.open
    return fixed + np.sum(prices * filled), pressure


def conserve(room, start, end, density, flows):
    """The nearest flows for which nobody appears or vanishes."""
    density = np.clip(density, 0, limit)
    density *= start.sum() / density.sum(axis=(1, 2, 3), keepdims=True)
    density = np.concatenate([start[None], density, end[None]])

    cell = np.arange(room.cells**3).reshape(room.open.shape)
    faces = list(enumerate(room.open_faces))
    before = np.concatenate([lower_part(cell, a)[is_open] for a, is_open in faces])
    after = np.concatenate([upper_part(cell, a)[is_open] for a, is_open in faces])
    face = np.arange(len(before))
    slope = sp.csr_matrix(
        (
            np.repeat([-1 / room.width, 1 / room.width], len(face)),
            (np.tile(face, 2), np.concatenate([before, after])),
        ),
        shape=(len(face), cell.size),
    )[:, cell[room.open]]
    laplacian = (slope.T @ slope).tocsr()
    scale = sp.diags(1 / laplacian.diagonal())
    ends = np.cumsum([is_open.sum() for is_open in room.open_faces])[:-1]
    for step, error in enumerate(imbalance(room, density, flows)):
        correction, _ = cg(laplacian, error[room.open], rtol=1e-11, atol=1e-12, M=scale)
        changes = np.split(slope @ correction, ends)
        for flow, is_open, change in zip(flows, room.open_faces, changes):
            flow[step][is_open] += change
    return density, flows


# %% [markdown]
# ## Solving It, Coarse to Fine
# The plan for 16 x 16 x 16 cells is the start for the one with twice as many each way.
levels = [(16, 8), (32, 16)]


def refine(values, shape, inner_axis=None):
    """Interpolate to a finer grid. Along `inner_axis` the edges have no values."""
    for axis, new in enumerate(shape):
        old = values.shape[axis]
        if axis == inner_axis:
            points = (np.arange(new) + 1) * (old + 1) / (new + 1) - 1
        else:
            points = (np.arange(new) + 0.5) * old / new - 0.5
        points = np.clip(points, 0, old - 1)
        below = np.minimum(points.astype(int), old - 2)
        weight = (points - below).reshape([-1 if a == axis else 1 for a in range(4)])
        values = (1 - weight) * values.take(below, axis) + weight * values.take(
            below + 1, axis
        )
    return values


def solve_level(room, gravity, coarse=None):
    """Solve on one grid, from the result on a coarser one."""
    start, end = room.crowd()
    potential_shape = (room.steps, *room.open.shape)
    if coarse is None:
        time = np.linspace(0, 1, room.steps + 1)[1:-1, None, None, None]
        guess = [(1 - time) * start + time * end, *map(np.zeros, room.shapes[1:])]
        potential = np.zeros(potential_shape)
    else:
        old = [coarse["density"][1:-1], *coarse["flows"]]
        guess = [refine(*args) for args in zip(old, room.shapes, range(4))]
        potential = refine(coarse["potential"], potential_shape)

    program = build_program(room, start, end, gravity)
    guess = np.concatenate([g.ravel() for g in guess])
    guess = np.clip(guess, program.lower_bounds, program.upper_bounds)
    result = jc.solve(
        program,
        initial_solution=SaddleState(
            primal=jnp.asarray(guess),
            dual_ineq=jnp.zeros(0),
            dual_eq=jnp.asarray(potential.ravel()),
        ),
        update_mode="pdhg",
        primal_grad_norm_tolerance=3e-3,
        primal_feasibility_tolerance=1e-2,
        max_seconds=120,
        precision="float32",
    )
    solution = result["solution"]
    potential = np.asarray(solution.dual_eq, float).reshape(potential_shape)
    density, flows = room.unpack(solution.primal)
    density, flows = np.array(density, float), [np.array(f, float) for f in flows]
    density, flows = conserve(room, start, end, density, flows)
    bound, pressure = lower_bound(room, start, end, gravity, potential)

    share = 1 / (start.sum() * room.steps)  # makes it the action per person
    kinetic = share * energy(density, flows)
    action = kinetic - share * lift(room, gravity, density)
    gap = (action - share * bound) / kinetic
    print(
        f"  {room.cells}^3 cells, {room.steps} steps, {len(guess):,} variables: action "
        f"{action:.4f}, within {100 * gap:.2f}% of the best "
        f"({result['solve_seconds']:.1f} s)"
    )
    assert np.abs(imbalance(room, density, flows)).max() < 1e-8
    assert density.min() >= 0 and density.max() < 1.01 * limit
    assert -1e-9 < gap < 0.01
    return dict(
        density=density, flows=flows, potential=potential, pressure=pressure
    )


plans = {}
for gravity in (2.0, 0.0):
    print(f"Gravity {gravity:g}:")
    result = None
    for cells, steps in levels:
        room = Room(cells, steps)
        result = solve_level(room, gravity, result)
    plans[gravity] = result

# %% [markdown]
# ## Following the People
# Dots start evenly spread over the ball and move with the velocity where they are.
# As in the flat example, those that never arrive are left out, and each of the others
# makes up a small difference inside the heart, so that they fill it evenly. This grid
# is coarser than the flat one, so more of them lose their way.
num_people, substeps, num_frames = 2600, 24, 97


def spread(count, is_in, centre, reach):
    """Points evenly spread over a shape: a sequence that fills a cube, cut to it."""
    ratio = 1.2207440846  # solves ratio^4 = ratio + 1
    turns = np.arange(1, 60 * count)[:, None] / ratio ** np.arange(1, 4)
    points = (centre + reach * (2 * ((0.5 + turns) % 1) - 1)).T
    return points[:, is_in(*points)][:, :count]


def look_up(values, people, face_axis=None):
    """The values at each of the people, from those at cells or at faces."""
    places = people * room.cells - 0.5
    if face_axis is not None:
        places[face_axis] += 0.5
    return map_coordinates(values, places, order=1, mode="nearest")


def follow(plan):
    """Where each of the people is, after every small move."""
    speeds = []
    for axis, (flow, density) in enumerate(zip(plan["flows"], on_faces(plan["density"]))):
        edges = [(1, 1) if a == axis + 1 else (0, 0) for a in range(4)]
        speeds.append(np.pad(flow / np.maximum(density, thin), edges))

    def velocity(step, people):
        return np.array([look_up(s[step], people, a) for a, s in enumerate(speeds)])

    people = spread(num_people, in_ball, ball_centre, ball_radius)
    path, move = [people], room.duration / substeps
    for step in np.repeat(np.arange(room.steps), substeps):
        halfway = people + move / 2 * velocity(step, people)
        people = people + move * velocity(step, halfway)
        path.append(people)
    return np.array(path)


def fill_heart(path):
    """Leave out the people who never arrive, and spread the others evenly."""
    cell = np.clip((path * room.cells).astype(int), 0, room.cells - 1)
    inside = room.inside[cell[:, 0], cell[:, 1], cell[:, 2]]
    path, inside = path[:, :, inside[-1]], inside[:, inside[-1]]
    places = spread(path.shape[2], in_heart, heart_centre, 0.3)
    distance = np.sqrt(((path[-1][:, :, None] - places[:, None, :]) ** 2).sum(axis=0))
    _, place = linear_sum_assignment(distance**2)
    change = places[:, place] - path[-1]
    # Each one moves over from the moment they are inside for good.
    moves_inside = np.cumprod(inside[::-1], axis=0)[::-1].cumsum(axis=0)
    done = (moves_inside / moves_inside[-1])[:, None]
    return path + done**2 * (3 - 2 * done) * change, np.sqrt((change**2).sum(axis=0))


# %% [markdown]
# ## Write the Page
# The page holds the dots' places and the pressure on them, as whole numbers of 16 and
# 8 bits. `crowd_least_action_3d_viewer.html` draws them with WebGL and needs no other
# libraries, so the finished page works offline.


def encode(values, dtype):
    largest = np.iinfo(dtype).max
    numbers = np.round(np.clip(values, 0, 1) * largest).astype(dtype)
    return base64.b64encode(numbers.tobytes()).decode()


page_plans = {}
for gravity, plan in plans.items():
    everyone = follow(plan)
    path, change = fill_heart(everyone)
    arrived = path.shape[2] / everyone.shape[2]

    # Who takes the upper window: where are they when they are nearest to its middle?
    crossing = np.argmin(np.abs(path[:, 0] - 0.5), axis=0)
    between = (windows[0][1][1] + windows[1][1][0]) / 2
    upper = path[crossing, 2, np.arange(path.shape[2])] > between
    print(
        f"Gravity {gravity:g}: {100 * upper.mean():.0f}% of the dots take the upper "
        f"window. {100 * arrived:.0f}% arrive, and move {np.median(change):.3f} to "
        f"their places ({change.max():.3f} at most)"
    )
    assert arrived > 0.75 and change.max() < 0.12

    # Nothing presses at the very start and end, where the density is given.
    pressure = np.pad(plan["pressure"], ((1, 1), (0, 0), (0, 0), (0, 0)))
    pressure /= np.quantile(pressure[pressure > 0], 0.97)
    frames = np.linspace(0, len(path) - 1, num_frames).round().astype(int)
    heat = [look_up(pressure[round(f / substeps)], path[f]) for f in frames]
    page_plans[f"{gravity:g}"] = dict(
        count=path.shape[2],
        frames=num_frames,
        position=encode(path[frames].transpose(0, 2, 1), "<u2"),
        heat=encode(heat, "u1"),
        upper=encode(upper, "u1"),
        upperShare=round(100 * upper.mean()),
        lost=round(100 * (1 - arrived)),
    )

page_data = dict(
    plans=page_plans,
    wall=[wall_from, wall_to],
    windows=windows,
    heart=dict(centre=heart_centre.tolist(), size=heart_size, mouth=opening),
)
# In a notebook there is no __file__, and the viewer is in the working directory.
folder = Path(__file__).parent if "__file__" in globals() else Path()
viewer = (folder / "crowd_least_action_3d_viewer.html").read_text(encoding="utf-8")
page = viewer.replace("/*DATA*/", json.dumps(page_data))
Path("crowd_least_action_3d.html").write_text(page, encoding="utf-8")
print("Wrote crowd_least_action_3d.html: open it in a browser, and drag to rotate")

# %%
