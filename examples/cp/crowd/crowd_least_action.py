# %% [markdown]
# # Moving a Crowd With the Least Action
# A crowd stands in a disc on one side of a wall. A moment later it has to fill a
# heart on the other side. The wall has two gaps, a narrow one straight ahead and a
# wider one further up. The heart has a solid wall of its own, with one opening at the
# top. Who should go where, and when?
#
# Mechanics has an old answer: the principle of least action. The action is the
# kinetic energy minus the potential energy, added up over time. For most mechanical
# systems it is not convex, and nature only makes it stationary. For a crowd it is
# convex, once it is written with the right variables, so `jc.solve` finds the plan
# that beats all others (Benamou and Brenier, 2000).
#
# The example solves it twice. Without gravity, the crowd flows round the obstacles.
# With gravity, it flies over them in an arc and drops into the heart.
#
# A limit on how tightly people may stand is one more bound on the variables. It
# makes queues at the gaps and at the opening. The solver's duals then say where the
# queues press, and prove that the plan is best.

# %%
import os

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import map_coordinates
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import splu

import jaddle.jaddle_convex as jc
import jaddle.jaddle_optimisers as jo
from jaddle.jaddle_basic_types import SaddleState

jo.configure_jax("float64")

# %% [markdown]
# ## The Room
# The room is a square with sides of length 1, and the move takes a time of 1. Both
# are cut into equal pieces: the room into cells, and the time into steps. A density
# belongs to a cell, at the start or the end of a step. A flow belongs to a face
# between two cells, during a step. No flow crosses the wall. The heart's own wall has
# no thickness: it is made of the faces between a cell inside and a cell outside.
#
# A density of 1 is the crowd's density in the disc at the start.
gaps = [(6 / 16, 7 / 16), (10 / 16, 12 / 16)]  # from y to y
wall_from, wall_to = 7 / 16, 9 / 16  # from x to x
heart_x, heart_y, heart_size = 13 / 16, 0.42, 0.155
opening = 1 / 16  # half its width


def in_heart(x, y):
    u, v = (x - heart_x) / heart_size, (y - heart_y) / heart_size
    return (u**2 + v**2 - 1) ** 3 < u**2 * v**3


def in_opening(x, y):
    return (np.abs(x - heart_x) < opening) & (y > heart_y)


class Room:
    def __init__(self, cells, steps, gaps=None):
        self.cells, self.steps = cells, steps
        self.width, self.duration = 1 / cells, 1 / steps
        middle = (np.arange(cells) + 0.5) / cells
        self.x, self.y = np.meshgrid(middle, middle, indexing="ij")
        self.open = np.ones((cells, cells), dtype=bool)
        if gaps:
            self.open = (self.x < wall_from) | (self.x > wall_to)
            for low, high in gaps:
                self.open |= (self.y > low) & (self.y < high)
        # A face lets people through if the cells on both its sides are open.
        self.open_x = self.open[1:] & self.open[:-1]
        self.open_y = self.open[:, 1:] & self.open[:, :-1]
        self.inside = in_heart(self.x, self.y)
        if gaps:
            self.open_x &= self.inside[1:] == self.inside[:-1]
            self.open_y &= (self.inside[:, 1:] == self.inside[:, :-1]) | in_opening(
                self.x[:, 1:], self.y[:, 1:]
            )
        # The variables: densities between the first and last, and two flows.
        self.shapes = [
            (steps - 1, cells, cells),
            (steps, cells - 1, cells),
            (steps, cells, cells - 1),
        ]
        self.ends = np.cumsum([np.prod(shape) for shape in self.shapes])

    def unpack(self, variables):
        pieces = jnp.split(variables, self.ends[:-1])
        return [p.reshape(shape) for p, shape in zip(pieces, self.shapes)]


def disc(room, x, y, radius):
    distance = np.hypot(room.x - x, room.y - y)
    return np.clip((radius - distance) / room.width + 0.5, 0, 1)  # a soft edge


def crowd(room):
    """The first and the last density, with the same number of people in both."""
    start, end = disc(room, 0.2, 0.4, 0.15), room.inside.astype(float)
    return start, end * start.sum() / end.sum()


# %% [markdown]
# ## The Convex Program
# The natural variables are density and velocity, but then the energy is not convex,
# and neither is the rule that nobody appears or vanishes. Benamou and Brenier used
# the flow, `flow = density * velocity`, instead. The energy `flow^2 / (2 density)`
# is convex, and the rule is linear:
#
#     minimise    sum of flow^2 / (2 density) - gravity * height * density
#     subject to  change of density + net flow out of the cell = 0
#                 0 <= density <= limit
#
# Gravity's term is linear, so it costs nothing in difficulty. It has a minus sign, so
# the least action likes to be high up on the way: that is why a ball flies in an arc.
#
# A face's density is the mean over its two cells and both ends of the step. In an
# empty cell the energy would divide by zero, so a thin crowd is added everywhere
# to share the load. It makes the action a little too small, and the solver's job a
# lot easier.
thin = 0.005


def on_faces(density):
    middle = (density[1:] + density[:-1]) / 2
    return (middle[:, 1:] + middle[:, :-1]) / 2, (middle[..., 1:] + middle[..., :-1]) / 2


def energy(density, flow_x, flow_y):
    density_x, density_y = on_faces(density)
    energy_x = flow_x**2 / (density_x + thin)
    energy_y = flow_y**2 / (density_y + thin)
    return (energy_x.sum() + energy_y.sum()) / 2


def lift(room, gravity, density):
    """The potential energy, added up over time."""
    return gravity * (room.y * (density[1:] + density[:-1]) / 2).sum()


def imbalance(room, density, flow_x, flow_y, xp=np):
    """The rate at which people appear in each cell. It should be zero."""
    flow_x = xp.pad(flow_x, ((0, 0), (1, 1), (0, 0)))  # nobody leaves the room
    flow_y = xp.pad(flow_y, ((0, 0), (0, 0), (1, 1)))
    outflow = xp.diff(flow_x, axis=1) + xp.diff(flow_y, axis=2)
    return xp.diff(density, axis=0) / room.duration + outflow / room.width


def build_program(room, start, end, limit, gravity):
    def action(density, flow_x, flow_y):
        return energy(density, flow_x, flow_y) - lift(room, gravity, density)

    def with_ends(function):
        def of_variables(variables):
            density, flow_x, flow_y = room.unpack(variables)
            first, last = (jnp.asarray(d, density.dtype)[None] for d in (start, end))
            return function(jnp.concatenate([first, density, last]), flow_x, flow_y)

        return of_variables

    # Bounds of zero keep the wall empty and close the faces of both walls.
    upper = np.concatenate(
        [
            np.broadcast_to(np.where(is_open, top, 0.0), shape).ravel()
            for is_open, top, shape in zip(
                [room.open, room.open_x, room.open_y],
                [limit, np.inf, np.inf],
                room.shapes,
            )
        ]
    )
    lower = -upper
    lower[: room.ends[0]] = 0.0
    return jc.JaddleCP(
        num_variables=len(upper),
        objective=with_ends(action),
        constraints_eq=with_ends(lambda *plan: imbalance(room, *plan, jnp).ravel()),
        constraints_ineq=lambda variables: jnp.zeros(0, variables.dtype),
        lower_bounds=lower,
        upper_bounds=upper,
    )


# %% [markdown]
# ## A Bound That No Plan Can Beat
# The rule that nobody appears or vanishes has one dual for each cell and step. Call
# it the potential. At the best plan, everyone's velocity is the slope of the
# potential.
#
# Any potential at all proves a lower bound on the action. With the potential fixed,
# the best flow has a formula, and what is left is linear in the density: each cell
# has a price per person, at each time. The cheapest crowd fills the cheapest cells
# up to the limit until everyone has a place. No real plan can cost less.
#
# In the cells it fills, the difference to the price of the last one is the pressure:
# what it would save to let one more person in.
#
# The solver's own plan breaks the rule by a tiny amount. Before it is compared with
# the bound, its flows are corrected so that it does not.


def lower_bound(room, start, end, limit, gravity, potential):
    """The bound, and the pressure in each cell between the steps."""
    slope_x = np.diff(potential, axis=1) / room.width * room.open_x
    slope_y = np.diff(potential, axis=2) / room.width * room.open_y
    # Each cell gets half of the energy per person on each of its faces.
    kinetic = np.zeros_like(potential)
    kinetic[:, 1:] += slope_x**2 / 4
    kinetic[:, :-1] += slope_x**2 / 4
    kinetic[..., 1:] += slope_y**2 / 4
    kinetic[..., :-1] += slope_y**2 / 4

    rate = potential / room.duration
    price = -np.diff(rate, axis=0) - (kinetic[1:] + kinetic[:-1]) / 2
    price -= gravity * room.y
    fixed = np.sum((rate[-1] - kinetic[-1] / 2) * end)
    fixed -= np.sum((rate[0] + kinetic[0] / 2) * start) + thin * kinetic.sum()
    fixed -= gravity * np.sum(room.y * (start + end)) / 2

    prices = np.sort(price[:, room.open], axis=1)
    people = start.sum()
    filled = np.clip(people - limit * np.arange(prices.shape[1]), 0, limit)
    last_price = prices[:, np.count_nonzero(filled) - 1]
    pressure = np.maximum(last_price[:, None, None] - price, 0) * room.open
    return fixed + np.sum(prices * filled), pressure


def conserve(room, start, end, limit, density, flow_x, flow_y):
    """The nearest flows for which nobody appears or vanishes."""
    density = np.clip(density, 0, limit)
    density *= start.sum() / density.sum(axis=(1, 2), keepdims=True)
    density = np.concatenate([start[None], density, end[None]])

    cell = np.arange(room.cells**2).reshape(room.cells, room.cells)
    before = np.concatenate([cell[:-1][room.open_x], cell[:, :-1][room.open_y]])
    after = np.concatenate([cell[1:][room.open_x], cell[:, 1:][room.open_y]])
    face = np.arange(len(before))
    slope = sp.csr_matrix(
        (
            np.repeat([-1 / room.width, 1 / room.width], len(face)),
            (np.tile(face, 2), np.concatenate([before, after])),
        ),
        shape=(len(face), cell.size),
    )
    unknown = cell[room.open][1:]  # one cell is fixed, as only slopes matter
    laplacian = (slope.T @ slope)[unknown][:, unknown].tocsc()
    error = imbalance(room, density, flow_x, flow_y).reshape(room.steps, -1)
    correction = np.zeros_like(error)
    correction[:, unknown] = splu(laplacian).solve(error[:, unknown].T).T
    change = (slope @ correction.T).T
    flow_x[:, room.open_x] += change[:, : room.open_x.sum()]
    flow_y[:, room.open_y] += change[:, room.open_x.sum() :]
    return density, flow_x, flow_y


# %% [markdown]
# ## Solving It, Coarse to Fine
# The program is solved on a coarse grid first. Its plan and potential are a good
# start for a grid with half the spacing, which is quicker than solving the fine one
# from nothing. The solver runs in single precision, which is much faster on a GPU,
# and everything that is checked is computed in double precision. The example is
# meant for a GPU: on a CPU the finest grid takes minutes.
levels = [(16, 8), (32, 16), (64, 32)]


def refine(values, shape, inner_axes=()):
    """Interpolate to a finer grid. Along `inner_axes` the edges have no values."""
    points = []
    for axis, (old, new) in enumerate(zip(values.shape, shape)):
        if axis in inner_axes:
            points.append((np.arange(new) + 1) * (old + 1) / (new + 1) - 1)
        else:
            points.append((np.arange(new) + 0.5) * old / new - 0.5)
    grid = np.meshgrid(*points, indexing="ij")
    return map_coordinates(values, grid, order=1, mode="nearest")


def solve_level(room, start, end, limit, gravity, coarse=None):
    """Solve on one grid, from the result on a coarser one (or the same one)."""
    potential_shape = (room.steps, room.cells, room.cells)
    if coarse is None:
        time = np.linspace(0, 1, room.steps + 1)[1:-1, None, None]
        guess = [(1 - time) * start + time * end, *map(np.zeros, room.shapes[1:])]
        potential = np.zeros(potential_shape)
    else:
        density, flow_x, flow_y = coarse["plan"]
        old = [density[1:-1], flow_x, flow_y]
        inner = [(0,), (1,), (2,)]
        guess = [refine(*args) for args in zip(old, room.shapes, inner)]
        potential = refine(coarse["potential"], potential_shape)

    program = build_program(room, start, end, limit, gravity)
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
    plan = [np.array(p, float) for p in room.unpack(solution.primal)]
    plan = conserve(room, start, end, limit, *plan)
    bound, pressure = lower_bound(room, start, end, limit, gravity, potential)
    share = 1 / (start.sum() * room.steps)  # makes it the action per person
    return dict(
        room=room,
        limit=limit,
        plan=plan,
        potential=potential,
        pressure=pressure,
        action=share * (energy(*plan) - lift(room, gravity, plan[0])),
        kinetic=share * energy(*plan),
        bound=share * bound,
        saving=share * pressure.sum(),  # for each 1 that the limit goes up
        seconds=result["solve_seconds"],
    )


def report(name, result):
    room, (density, flow_x, flow_y) = result["room"], result["plan"]
    # Compared with the kinetic energy, as the action itself can be near zero.
    gap = (result["action"] - result["bound"]) / result["kinetic"]
    print(
        f"{name}, {room.cells} x {room.cells} cells, {room.steps} steps: "
        f"action {result['action']:.4f}, within {100 * gap:.2f}% of the best "
        f"({result['seconds']:.1f} s)"
    )
    assert np.abs(imbalance(room, density, flow_x, flow_y)).max() < 1e-8
    assert density.min() >= 0 and density.max() < 1.01 * result["limit"]
    assert -1e-9 < gap < 0.01


# %% [markdown]
# ## An Empty Room
# Without a wall, and with the disc as the last shape too, the answer is known.
# Everyone flies like a ball that is thrown: ahead at a steady speed, and up and down
# in an arc that rises by an eighth of the gravity.
gravity = 2.0
distance, height = 0.5, 0.5
empty_room = None
for cells, steps in levels[:2]:
    room = Room(cells, steps)
    start, end = (disc(room, x, height, 0.15) for x in (0.25, 0.25 + distance))
    empty_room = solve_level(room, start, end, 1.0, gravity, coarse=empty_room)
    report("Empty room", empty_room)
exact = distance**2 / 2 - gravity * height - gravity**2 / 24
print(f"  the exact answer is {exact:.4f}")
assert abs(empty_room["action"] - exact) < 0.03 * empty_room["kinetic"]

# %% [markdown]
# ## Into the Heart
# Two plans, without gravity and with it. In both, nobody may ever stand closer to the
# others than at the start, which is a limit of 1 on the density.
results = {}
for name, pull in [("No gravity", 0.0), ("Gravity", gravity)]:
    result = None
    for cells, steps in levels:
        room = Room(cells, steps, gaps)
        result = solve_level(room, *crowd(room), 1.0, pull, coarse=result)
        report(name, result)
    results[name] = result


def share_through_gaps(result):
    room = result["room"]
    through = result["plan"][1][:, room.cells // 2 - 1].sum(axis=0)
    side = room.y[0]
    return [
        through[(side > low) & (side < high)].sum() / through.sum() for low, high in gaps
    ]


for name, result in results.items():
    _, far = share_through_gaps(result)
    print(f"{name}: {100 * far:.0f}% take the upper gap")
flying = results["Gravity"]

# %% [markdown]
# ## What the Duals Say
# First, the potential: everyone's velocity should be its slope.
#
# Then the pressure. Added up, it is what the action would fall by if the limit went
# up, per unit of the limit. Solving again with a limit 2% higher checks this. The
# action is convex in the limit, so the real saving is a little smaller. Both checks
# are on the plan with gravity.
room = flying["room"]
density, flow_x, _ = flying["plan"]
density_x, _ = on_faces(density)
velocity = flow_x / (density_x + thin)
slope = np.diff(flying["potential"], axis=1) / room.width * room.open_x
error = np.sqrt(np.average((velocity - slope) ** 2, weights=density_x))
speed = np.sqrt(np.average(velocity**2, weights=density_x))
print(f"The potential's slope is within {100 * error / speed:.1f}% of the velocity")
assert error < 0.05 * speed

raised = solve_level(room, *crowd(room), 1.02, gravity, coarse=flying)
predicted, saved = 0.02 * flying["saving"], flying["action"] - raised["action"]
print(f"A limit 2% higher: the duals predict {predicted:.5f} less, and it is {saved:.5f}")
assert 0.7 * predicted < saved < 1.1 * predicted

# %% [markdown]
# ## Following the People
# The plan gives a density and a flow, not people. To see some, put dots in the disc
# and let each one move with the velocity where it is.
#
# On a grid this drifts a little. The plan fills the heart evenly, but the dots end
# up to a few cells from where they should, and some at the edges of the crowd are
# left behind. So the drawing leaves out the dots that never arrive, and gives each
# of the others a place in an evenly filled heart. They make up the difference once
# they are inside it. This changes the drawing, and not the plan.
substeps = 24  # small moves in each step of the plan


def spread(num_people, x, y, radius):
    """Points evenly spread over a disc, like the seeds of a sunflower."""
    seed = np.arange(num_people) + 0.5
    distance, angle = radius * np.sqrt(seed / num_people), np.pi * (1 + 5**0.5) * seed
    return np.array([x + distance * np.cos(angle), y + distance * np.sin(angle)])


def follow(result, num_people=760):
    """Where each of the people is, after every small move."""
    room, (density, flow_x, flow_y) = result["room"], result["plan"]
    density_x, density_y = on_faces(density)
    speed_x = flow_x / np.maximum(density_x, thin)
    speed_y = flow_y / np.maximum(density_y, thin)
    # The room's own walls are faces too, that nobody crosses.
    speed_x = np.pad(speed_x, ((0, 0), (1, 1), (0, 0)))
    speed_y = np.pad(speed_y, ((0, 0), (0, 0), (1, 1)))

    people = spread(num_people, 0.2, 0.4, 0.15)

    def velocity(step, people):
        x, y = people * room.cells
        look_up = dict(order=1, mode="nearest")
        return np.array(
            [
                map_coordinates(speed_x[step], [x, y - 0.5], **look_up),
                map_coordinates(speed_y[step], [x - 0.5, y], **look_up),
            ]
        )

    path = [people]
    move = room.duration / substeps
    for step in np.repeat(np.arange(room.steps), substeps):
        halfway = people + move / 2 * velocity(step, people)
        people = people + move * velocity(step, halfway)
        path.append(people)
    return np.array(path)


def fill_heart(room, path):
    """Leave out the people who never arrive, and spread the others evenly."""
    cell = np.clip((path * room.cells).astype(int), 0, room.cells - 1)
    inside = room.inside[cell[:, 0], cell[:, 1]]
    path, inside = path[:, :, inside[-1]], inside[:, inside[-1]]
    num_people = path.shape[2]
    # The widest pattern with enough points inside the heart.
    for radius in np.linspace(0.4, 0.15, 1000):
        places = spread(3000, heart_x, heart_y, radius)
        places = places[:, in_heart(*places)]
        if places.shape[1] >= num_people:
            break
    places = places[:, :num_people]
    distance = np.hypot(*(path[-1][:, :, None] - places[:, None, :]))
    _, place = linear_sum_assignment(distance**2)
    change = places[:, place] - path[-1]
    # Each one moves over from the moment they are inside for good.
    moves_inside = np.cumprod(inside[::-1], axis=0)[::-1].cumsum(axis=0)
    done = (moves_inside / moves_inside[-1])[:, None]
    return path + done**2 * (3 - 2 * done) * change, np.hypot(*change)


paths = {}
for name, result in results.items():
    path = follow(result)
    paths[name], change = fill_heart(result["room"], path)
    arrived = paths[name].shape[2] / path.shape[2]
    print(
        f"{name}: {100 * arrived:.0f}% of the dots arrive, and move "
        f"{np.median(change):.3f} to their places ({change.max():.3f} at most)"
    )
    assert arrived > 0.85 and change.max() < 0.08

# %% [markdown]
# ## Draw Them
# Blue dots take the lower gap and orange ones the upper gap. The red shade is the
# pressure, which is zero wherever the limit does not hold anyone back.
lower_colour, upper_colour, wall_colour = "#2a6fbb", "#e08a1e", "0.25"
shades = LinearSegmentedColormap.from_list("pressure", ["#ffffff", "#e0604c"])


def colours(path):
    """The colour of each of the people, by the gap they are in at the middle."""
    x, y = path[:, 0], path[:, 1]
    crossing = np.argmin(np.abs(x - 0.5), axis=0)
    height = y[crossing, np.arange(y.shape[1])]
    return np.where(height > (gaps[0][1] + gaps[1][0]) / 2, upper_colour, lower_colour)


def set_up(axes):
    edges = [0, *np.ravel(gaps), 1]
    for low, high in zip(edges[::2], edges[1::2]):
        axes.add_patch(
            plt.Rectangle(
                (wall_from, low), wall_to - wall_from, high - low, color=wall_colour
            )
        )
    x, y = np.meshgrid(np.linspace(0, 1, 400), np.linspace(0, 1, 400))
    outline = np.where(in_opening(x, y), np.nan, in_heart(x, y))
    axes.contour(x, y, outline, [0.5], colors=wall_colour, linewidths=3.5)
    axes.set_xlim(0, 1)
    axes.set_ylim(0.05, 0.95)
    axes.set_aspect("equal")
    axes.set_xticks([])
    axes.set_yticks([])


def show_pressure(axes, pressure, top):
    return axes.imshow(
        pressure.T,
        origin="lower",
        extent=(0, 1, 0, 1),
        cmap=shades,
        vmin=0,
        vmax=top,
        interpolation="bilinear",
    )


figure, panels = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
for axes, (name, path) in zip(panels, paths.items()):
    set_up(axes)
    dot_colours = colours(path)
    for person in range(0, path.shape[2], 4):
        axes.plot(*path[:, :, person].T, color=dot_colours[person], lw=0.7, alpha=0.7)
    axes.set_title(f"{name}: action {results[name]['action']:.3f}")
set_up(panels[2])
queue = flying["pressure"].sum(axis=0)
show_pressure(panels[2], queue, queue.max())
panels[2].set_title("Where the queues press, with gravity")

# %% [markdown]
# The animation shows both plans side by side.
movie, panels = plt.subplots(1, 2, figsize=(9.6, 4.9), layout="constrained")
artists = []
for axes, (name, path) in zip(panels, paths.items()):
    set_up(axes)
    pressure = results[name]["pressure"]
    # Nothing presses at the very start and end, where the density is given.
    pressure = np.pad(pressure, ((1, 1), (0, 0), (0, 0)))
    image = show_pressure(axes, pressure[0], np.quantile(pressure[pressure > 0], 0.95))
    dots = axes.scatter(*path[0], s=5, c=colours(path), linewidths=0)
    artists.append((path, pressure, image, dots))
    axes.set_title(f"{name}: action {results[name]['action']:.3f}")

num_moving, hold = 110, 14  # frames, and how many to rest on the first and last
times = np.concatenate([np.zeros(hold), np.linspace(0, 1, num_moving), np.ones(hold)])


def draw(frame):
    for path, pressure, image, dots in artists:
        dots.set_offsets(path[round(times[frame] * (len(path) - 1))].T)
        # Fade from one step's pressure to the next one's.
        step = times[frame] * (len(pressure) - 1)
        before = min(int(step), len(pressure) - 2)
        after = step - before
        shade = (1 - after) * pressure[before] + after * pressure[before + 1]
        image.set_data(shade.T)


animation = FuncAnimation(movie, draw, frames=len(times))
# Saved next to where the script runs; matplotlib writes GIFs with Pillow.
animation.save("crowd_least_action.gif", writer=PillowWriter(fps=20), dpi=75)
print("Wrote crowd_least_action.gif")
plt.show()

# %%
