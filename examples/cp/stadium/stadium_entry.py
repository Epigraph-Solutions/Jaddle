# %% [markdown]
# # Getting Everyone to Their Seats
# It is 15 minutes to kick-off, and 10,000 people are still on their way to the
# stadium. Half of them come over a pedestrian bridge, as there is a river to the west.
# The others come from two car parks to the east. They queue at the turnstiles of four
# gates, walk through a concourse and find a seat. Each ticket is for one gate, and
# often not the nearest one. How fast can everyone get in? What do the tickets cost,
# compared with a stadium where any gate will do? And are the turnstiles in the right
# places?
#
# `../crowd/crowd_least_action.py` moves a crowd with the least action. This example
# keeps its variables, the density and the flow, and changes the rest:
#
# - Nobody has to be anywhere at a set time. Each minute that someone is not in the
#   stands costs one, so the plan gets them there as early as it can.
# - Walking has a top speed, and a dense crowd is slower.
# - Turnstiles let through so many people per minute, and only inwards.
# - People arrive over time.
# - There is one crowd for each kind of ticket, and they share the space.
#
# The program stays convex, so `jc.solve` finds the best plan, and the duals prove how
# close it is and say what one more turnstile is worth.
#
# The plan is the best that a perfectly coordinated crowd could do. Real people do not
# know where the queues are, so expect longer waits: `stadium_agents.py` simulates them
# one by one. Once inside, anyone may take any seat. This is not a safety or evacuation
# assessment.

# %%
import os

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from scipy.ndimage import map_coordinates
from scipy.sparse.linalg import splu

import jaddle.jaddle_convex as jc
import jaddle.jaddle_optimisers as jo
from jaddle.jaddle_basic_types import SaddleState

jo.configure_jax("float64")

# %% [markdown]
# ## The Numbers
# Lengths are in metres and times in minutes. Two rates come from the Guide to Safety
# at Sports Grounds (the Green Guide, 6th edition): a turnstile passes at most 660
# people an hour, and a level walkway at most 82 per minute for each metre of width.
#
# Speed falls in a straight line from `walking` when alone to zero at `jam` people per
# square metre. The flow, density times speed, then peaks at half of `jam`. The
# walking speed is chosen so that the peak is 82, which makes it 1.37 m/s. The other
# numbers are made up.
minutes, arriving = 15.0, 8.0  # people arrive evenly over the first 8 minutes
people = 10_000
jam = 4.0  # people per square metre
walking = 4 * 82 / jam  # metres per minute
per_turnstile = 660 / 60  # people per minute
free_seats = 1.0  # per square metre of the stands, as others are seated already

size = (384.0, 256.0)
pitch = (64.0, 40.0)  # half its length and width, with the space around it
stands, wall = 24.0, 40.0  # how far from the pitch they end
gate_width, entrance_width = 32.0, 16.0
gates = {"West": (0, -1), "East": (0, 1), "South": (1, -1), "North": (1, 1)}
entrances = [[0.0], [-40.0, 0.0, 40.0]]  # into the stands: at the ends, on the sides
river = (-168.0, -144.0)  # from x to x
bridge = (-48.0, -40.0)  # from y to y

# The middle of each place where people arrive, and its share of them. The first is
# the far bank of the river. Each is 24 metres wide and 64 metres long.
arrivals = {
    "bridge": (-180.0, -40.0, 0.5),
    "north car park": (148.0, 88.0, 0.3),
    "south car park": (148.0, -88.0, 0.2),
}

# For each kind of ticket, its share of the people and the gates that it opens. A gate
# belongs to one kind. The stands along the pitch hold more than the ones at its ends.
# Where people come from has nothing to do with their ticket.
any_gate = {"any": (1.0, list(gates))}
by_ticket = {
    "West": (0.2, ["West"]),
    "East": (0.2, ["East"]),
    "South": (0.3, ["South"]),
    "North": (0.3, ["North"]),
}


# %% [markdown]
# ## The Venue
# As in the other example, a density belongs to a cell and a flow to a face between
# two cells. Walls are closed faces, with no thickness. A gate is a row of faces in the
# outer wall, and its turnstiles share their rate evenly over its width. Nobody walks on
# the pitch or the river. The bridge needs no rule of its own: it is a strip of open
# cells, and the speed limit says how many can cross.
#
# Each kind of ticket has its own densities and flows, on the same cells and faces. For
# its crowd, the other gates are walls. The arrays have the axes step, ticket, x and y.
CLOSED, STANDS, CONCOURSE, OUTSIDE = range(4)
eager = 0.03  # how much people like to wait near a gate; see the next section


class Venue:
    def __init__(self, width, steps, rounding, tickets, turnstiles):
        self.width, self.steps, self.duration = width, steps, minutes / steps
        self.tickets, self.turnstiles = tickets, turnstiles
        self.rounding = rounding * walking
        x, y = (np.arange(s / width) * width + (width - s) / 2 for s in size)
        self.x, self.y = np.meshgrid(x, y, indexing="ij")
        over = np.abs(self.x) - pitch[0], np.abs(self.y) - pitch[1]
        distance = np.hypot(*(np.maximum(o, 0) for o in over))
        self.zone = np.digitize(distance, [1e-9, stands, wall])
        in_river = (self.x > river[0]) & (self.x < river[1])
        self.zone[in_river & ((self.y < bridge[0]) | (self.y > bridge[1]))] = CLOSED
        self.open = self.zone != CLOSED
        self.seats = self.zone == STANDS
        self.most = np.where(self.seats, free_seats, jam) * self.open

        faces = [self.faces(axis) for axis in (0, 1)]
        self.low, self.high, self.gate = zip(*faces)
        crowds = len(tickets)
        self.shapes = [(steps, crowds, *a.shape[-2:]) for a in (self.x, *self.high)]
        self.ends = np.cumsum([np.prod(shape) for shape in self.shapes])

        # What a minute costs in each cell: nothing in the stands, and one outside
        # them, plus a little for the distance to the nearest gate that is theirs.
        self.cost = np.ones((crowds, *self.x.shape))
        for cost, (_, allowed) in zip(self.cost, tickets.values()):
            away = []
            for axis, side in (gates[name] for name in allowed):
                middle = [0.0, 0.0]
                middle[axis] = side * (pitch[axis] + wall)
                away.append(np.hypot(self.x - middle[0], self.y - middle[1]))
            cost += eager * np.min(away, axis=0) / 100 * (self.zone == OUTSIDE)
            cost[self.seats] = 0

        # The people who arrive in each step, as a density.
        clock = np.minimum(np.arange(steps + 1) * self.duration / arriving, 1)
        where = np.zeros_like(self.x)
        for at_x, at_y, share in arrivals.values():
            near = (np.abs(self.x - at_x) < 12) & (np.abs(self.y - at_y) < 32)
            where += share * near / near.sum()
        shares = np.array([share for share, _ in tickets.values()])
        arriving_now = np.diff(clock)[:, None] * shares * people / width**2
        self.arriving = arriving_now[..., None, None] * where
        self.arrived = np.cumsum(arriving_now, axis=0)

    def faces(self, axis):
        """The least and the most flow of each crowd through each face, and its gate."""
        before = (slice(None, -1), slice(None))[:: 1 - 2 * axis]
        after = (slice(1, None), slice(None))[:: 1 - 2 * axis]
        zones = np.sort([self.zone[before], self.zone[after]], axis=0)
        across, along = (self.x, self.y)[:: 1 - 2 * axis]
        across, along = (across[before] + across[after]) / 2, along[before]

        is_open = (zones[0] != CLOSED) & (zones[0] == zones[1])
        for middle in entrances[axis]:
            in_entrance = np.abs(along - middle) < entrance_width / 2
            is_open |= in_entrance & (zones[0] == STANDS) & (zones[1] == CONCOURSE)
        gate = np.full(is_open.shape, "", dtype=object)
        high = np.where(is_open, np.inf, 0.0) * np.ones((len(self.tickets), 1, 1))
        low = -high
        for name, (gate_axis, side) in gates.items():
            if gate_axis == axis:
                here = (zones[0] == CONCOURSE) & (zones[1] == OUTSIDE)
                here &= (np.abs(along) < gate_width / 2) & (across * side > 0)
                rate = self.turnstiles[name] * per_turnstile / gate_width
                crowd = self.crowd_of(name)
                (low if side > 0 else high)[crowd, here] = -side * rate  # only inwards
                gate[here] = name
        return low, high, gate

    def crowd_of(self, name):
        """The crowd whose tickets are for this gate."""
        return [name in allowed for _, allowed in self.tickets.values()].index(True)

    def unpack(self, variables, split=np.split):
        pieces = split(variables, self.ends[:-1])
        return [p.reshape(shape) for p, shape in zip(pieces, self.shapes)]


# %% [markdown]
# ## The Convex Program
#     minimise    the time people spend outside the stands
#     subject to  change of density + net flow out of the cell = arrivals
#                 sum of |flow| <= walking * all * (1 - all / jam)
#                 |flow| <= walking * density
#                 all <= limit,   flow through a gate <= its turnstiles
#
# Here `all` is the density of all the crowds together. The first rule holds for each
# crowd. The second says how many people can pass, whatever their tickets are, so crowds
# that cross each other's way slow each other down. The third is for each crowd again:
# nobody is faster than when alone. With one crowd, it follows from the second.
#
# The rules do not tie the crowds' speeds together, as that would not be convex: one
# crowd can walk past another that stands still, as long as there is room in the total.
#
# The right side of the second rule is concave in the density, and the left side is
# convex in the flows, so the plans that keep to it form a convex set. It also holds
# people up at a doorway: at most 82 a minute can pass through each metre of it.
#
# Many plans are equally fast, as it makes no difference where people wait for a
# turnstile. Two small costs choose between them. Time outside the wall costs 3% more
# for each 100 metres to the nearest gate that their ticket is for, so people queue
# there and do not hang about where they arrive. And flow costs a little, which makes
# the plan smooth.
#
# The length of the flow is rounded off near zero, where it has a kink. This has to be
# a very small change. It lets a thin crowd walk too fast, and most of the people who
# are on their way are thinly spread: a few in each 100 square metres. The plan would
# use that, and spread them out even more.
effort = 0.02 / walking**2


def pad(values, axis, xp=jnp):
    """Add zeros at both ends of an axis."""
    widths = [(0, 0)] * values.ndim
    widths[axis] = (1, 1)
    return xp.pad(values, widths)


def between(values, axis):
    """The mean of each two neighbours along an axis."""
    values = jnp.moveaxis(values, axis, -1)
    return jnp.moveaxis((values[..., 1:] + values[..., :-1]) / 2, -1, axis)


def on_steps(density):
    """The mean density in each step. The venue starts empty."""
    return (density + jnp.concatenate([jnp.zeros_like(density[:1]), density[:-1]])) / 2


def total_cost(venue, density, flow_x, flow_y):
    waiting = jnp.asarray(venue.cost, density.dtype) * on_steps(density)
    push = effort / 2 * ((flow_x**2).sum() + (flow_y**2).sum())
    return venue.duration * (waiting.sum() + push)


def imbalance(venue, density, flow_x, flow_y, xp=jnp):
    """People who appear from nowhere, in each cell and step. It should be zero."""
    before = xp.concatenate([xp.zeros_like(density[:1]), density[:-1]])
    outflow = xp.diff(pad(flow_x, -2, xp), axis=-2)
    outflow += xp.diff(pad(flow_y, -1, xp), axis=-1)
    change = density - before + venue.duration / venue.width * outflow
    return change - xp.asarray(venue.arriving, density.dtype)


def most_flow(density):
    """The most that can flow through each face, for all the crowds together."""
    density = on_steps(density.sum(axis=1))
    around = [between(density, axis) for axis in (-2, -1)]
    return [walking * d * (1 - d / jam) for d in around]


def excess(venue, density, flow_x, flow_y):
    """How far each rule with an inequality is broken. Positive is too much."""
    rounding = venue.rounding
    # The flow along a face is the mean over the cells on its two sides.
    along_x = between(between(pad(flow_y, -1), -1), -2)
    along_y = between(between(pad(flow_x, -2), -2), -1)
    length_x = jnp.sqrt(flow_x**2 + along_x**2 + rounding**2) - rounding
    length_y = jnp.sqrt(flow_y**2 + along_y**2 + rounding**2) - rounding
    most_x, most_y = most_flow(density)
    together = [
        (length_x.sum(axis=1) - most_x) / walking,
        (length_y.sum(axis=1) - most_y) / walking,
    ]
    if len(venue.tickets) == 1:
        return together  # and the bounds of the density are its limit
    own = on_steps(density)
    return together + [
        length_x / walking - between(own, -2),
        length_y / walking - between(own, -1),
        density.sum(axis=1) - jnp.asarray(venue.most, density.dtype),
    ]


# %% [markdown]
# ## A Bound That No Plan Can Beat
# The conservation rule's dual is a potential: what each person who is added at that
# place and time would cost. Each inequality has a dual too.
#
# Any duals give a lower bound. Add the rules, times their duals, to the cost. For a
# real plan that never makes it larger. The sum is convex, so it lies above its tangent
# at the solver's plan, and the least value of the tangent is easy to find:
#
# - Where the slope for a flow is not quite zero, the speed limit bounds what the flows
#   can gain. That bound is concave in the density, so it has a tangent as well.
# - What is left is a price per person in each cell, for each crowd. The cheapest crowd
#   fills the cheapest cells first, until everyone who has arrived has a place.
#
# At a gate the slope is not zero, because the turnstiles hold the flow back. It says
# what a faster gate would save.


def lower_bound(venue, plan, potential, duals):
    """The bound, and what one more turnstile at each gate would save."""
    plan = [jnp.asarray(p) for p in plan]

    def with_rules(*plan):
        rules = (potential * imbalance(venue, *plan)).sum()
        rules += sum((d * e).sum() for d, e in zip(duals, excess(venue, *plan)))
        return total_cost(venue, *plan) + rules

    bound, (price, *slopes) = jax.value_and_grad(with_rules, (0, 1, 2))(*plan)
    bound, saving = float(bound), {}
    slopes = [np.asarray(s) for s in slopes]
    for slope, flow, low, high, gate in zip(
        slopes, plan[1:], venue.low, venue.high, venue.gate
    ):
        bound -= np.sum(slope * flow)
        for name in np.unique(gate[gate != ""]):
            crowd, here = venue.crowd_of(name), gate == name
            limit = low[crowd, here] + high[crowd, here]  # one of them is zero
            gain = np.maximum(-slope[:, crowd, here] * limit, 0).sum()
            bound -= gain
            saving[name] = gain / venue.turnstiles[name]
    # Away from the gates, what the crowds gain is at most the steepest of their slopes
    # times the sum of their flows.
    steepest = [
        np.max(np.abs(slope) * np.isinf(high), axis=1)
        for slope, high in zip(slopes, venue.high)
    ]

    def gain_elsewhere(density):
        spare = len(venue.tickets) * venue.rounding
        most = most_flow(density)
        return sum((s * (m + spare)).sum() for s, m in zip(steepest, most))

    gain, change = jax.value_and_grad(gain_elsewhere)(plan[0])
    price = np.asarray(price - change)
    bound -= float(gain) + np.sum(price * plan[0])

    price = price[..., venue.open]
    order = np.argsort(price, axis=-1)
    room = venue.most[venue.open][order]
    filled = np.cumsum(room, axis=-1) - room
    crowd = np.clip(venue.arrived[..., None] - filled, 0, room)
    bound += np.sum(np.take_along_axis(price, order, axis=-1) * crowd)
    return float(bound), saving


def conserve(venue, density, flow_x, flow_y):
    """The nearest flows for which nobody appears or vanishes."""
    density = np.clip(density, 0, venue.most)
    density *= (venue.arrived / density.sum(axis=(2, 3)))[..., None, None]
    error = imbalance(venue, density, flow_x, flow_y, np)
    cell = np.arange(venue.x.size).reshape(venue.x.shape)
    unknown = cell[venue.open][1:]  # one cell is fixed, as only slopes matter
    for crowd in range(len(venue.tickets)):
        open_x, open_y = (h[crowd] > l[crowd] for l, h in zip(venue.low, venue.high))
        before = np.concatenate([cell[:-1][open_x], cell[:, :-1][open_y]])
        after = np.concatenate([cell[1:][open_x], cell[:, 1:][open_y]])
        face = np.arange(len(before))
        slope = sp.csr_matrix(
            (
                np.repeat([-1.0, 1.0], len(face)),
                (np.tile(face, 2), np.concatenate([before, after])),
            ),
            shape=(len(face), cell.size),
        )
        laplacian = (slope.T @ slope)[unknown][:, unknown].tocsc()
        wrong = error[:, crowd].reshape(venue.steps, -1)
        correction = np.zeros_like(wrong)
        correction[:, unknown] = splu(laplacian).solve(wrong[:, unknown].T).T
        change = (slope @ correction.T).T * venue.width / venue.duration
        flow_x[:, crowd, open_x] += change[:, : open_x.sum()]
        flow_y[:, crowd, open_y] += change[:, open_x.sum() :]
    return density, flow_x, flow_y


# %% [markdown]
# ## Solving It in Stages
# The smaller the rounding, the harder the program. So the first solve rounds more, and
# its plan is the start for the next one, which rounds less. The solver measures flows
# in units of 8 people per metre and minute: then they are closer to the densities in
# size, and it needs far fewer iterations. It runs in single precision, and everything
# that is checked is computed in double precision.
#
# For a sharper picture, add a stage with a finer grid at the end, such as
# `(4.0, 60, 0.001)`: cells of 4 metres and 60 steps. It has 8 times as many variables,
# and takes much longer.
levels = [(8.0, 30, 0.005), (8.0, 30, 0.002), (8.0, 30, 0.001)]
units = [1.0, 8.0, 8.0]


def refine(values, shape, inner_axis=None):
    """Interpolate to a finer grid. Along `inner_axis` the edges have no values."""
    points = []
    for axis, (old, new) in enumerate(zip(values.shape, shape)):
        if axis - len(shape) == inner_axis:
            points.append((np.arange(new) + 1) * (old + 1) / (new + 1) - 1)
        else:
            points.append((np.arange(new) + 0.5) * old / new - 0.5)
    grid = np.meshgrid(*points, indexing="ij")
    return map_coordinates(values, grid, order=1, mode="nearest")


def join(pieces):
    return jnp.concatenate([p.ravel() for p in pieces])


def solve_level(venue, coarse=None):
    """Solve one stage, from the result of the one before."""
    guess = [np.zeros(shape) for shape in venue.shapes]
    potential = np.zeros(venue.shapes[0])
    rules = jax.eval_shape(lambda *plan: excess(venue, *plan), *guess)
    duals = [np.zeros(rule.shape) for rule in rules]
    if coarse is not None:
        inner = [None, -2, -1]
        guess = [refine(*a) for a in zip(coarse["guess"], venue.shapes, inner)]
        potential = refine(coarse["potential"], venue.shapes[0])
        shorter = venue.duration / coarse["venue"].duration
        inner = [-2, -1, -2, -1, None]
        duals = [
            shorter * refine(old, dual.shape, axis)
            for old, dual, axis in zip(coarse["duals"], duals, inner)
        ]

    def of_variables(function):
        def scaled(variables):
            pieces = venue.unpack(variables, jnp.split)
            return function(*(p * unit for p, unit in zip(pieces, units)))

        return scaled

    def scale(pieces):
        return np.concatenate(
            [
                np.broadcast_to(p / unit, shape).ravel()
                for p, unit, shape in zip(pieces, units, venue.shapes)
            ]
        )

    lower = scale([np.zeros_like(venue.most), *venue.low])
    upper = scale([venue.most, *venue.high])
    program = jc.JaddleCP(
        num_variables=len(upper),
        objective=of_variables(lambda *plan: total_cost(venue, *plan)),
        constraints_eq=of_variables(lambda *plan: imbalance(venue, *plan).ravel()),
        constraints_ineq=of_variables(lambda *plan: join(excess(venue, *plan))),
        lower_bounds=lower,
        upper_bounds=upper,
    )
    result = jc.solve(
        program,
        initial_solution=SaddleState(
            primal=jnp.asarray(np.clip(scale(guess), lower, upper)),
            dual_ineq=join(duals),
            dual_eq=jnp.asarray(potential.ravel()),
        ),
        update_mode="alternating",
        primal_grad_norm_tolerance=1e-3,
        primal_feasibility_tolerance=3e-4,
        max_epochs=1200,
        precision="float32",
    )
    solution = result["solution"]
    guess = venue.unpack(np.array(solution.primal, float))
    guess = [p * unit for p, unit in zip(guess, units)]
    potential = np.array(solution.dual_eq, float).reshape(venue.shapes[0])
    new_duals = np.maximum(np.array(solution.dual_ineq, float), 0)
    ends = np.cumsum([dual.size for dual in duals])
    new_duals = np.split(new_duals, ends[:-1])
    duals = [new.reshape(old.shape) for new, old in zip(new_duals, duals)]

    bound, saving = lower_bound(venue, guess, potential, duals)
    plan = conserve(venue, *(p.copy() for p in guess))
    each = venue.width**2 / people  # turns a sum of densities into a mean over people
    return dict(
        venue=venue,
        guess=guess,
        potential=potential,
        duals=duals,
        plan=plan,
        cost=each * float(total_cost(venue, *map(jnp.asarray, plan))),
        bound=each * bound,
        saving={name: each * s for name, s in saving.items()},
        excess=max(float(e.max()) for e in excess(venue, *map(jnp.asarray, plan))),
        seconds=result["solve_seconds"],
    )


def seated(result):
    """How many people with each ticket are in the stands, after each step."""
    venue = result["venue"]
    in_stands = result["plan"][0][..., venue.seats].sum(axis=-1) * venue.width**2
    return np.concatenate([np.zeros_like(in_stands[:1]), in_stands])


def mean_minutes(result):
    """The mean time from arrival to seat, or to the kick-off for the late ones."""
    venue = result["venue"]
    waiting = np.pad(venue.arrived, ((1, 0), (0, 0))) * venue.width**2 - seated(result)
    return np.trapezoid(waiting.sum(axis=1), dx=venue.duration) / people


def through(result, name):
    """How many people come through a gate."""
    venue = result["venue"]
    return sum(
        np.abs(flow[..., gate == name]).sum() * venue.width * venue.duration
        for flow, gate in zip(result["plan"][1:], venue.gate)
    )


def on_bridge(result):
    """How many people cross the middle of the bridge per minute, in each step."""
    venue = result["venue"]
    middle = np.searchsorted(venue.x[:, 0], sum(river) / 2) - 1
    return result["plan"][1][:, :, middle].sum(axis=(1, 2)) * venue.width


def too_fast(result):
    """The share of the walking that is above the speed limit, without any rounding."""
    density, flow_x, flow_y = result["plan"]
    along_x = between(between(pad(flow_y, -1), -1), -2)
    along_y = between(between(pad(flow_x, -2), -2), -1)
    over = total = 0
    for flow, along, axis in [(flow_x, along_x, -2), (flow_y, along_y, -1)]:
        length = np.hypot(flow, along)
        over += np.maximum(length - walking * between(on_steps(density), axis), 0).sum()
        total += length.sum()
    return float(over / total)


def report(name, result):
    venue, (density, *flows) = result["venue"], result["plan"]
    gap = result["cost"] / result["bound"] - 1
    print(
        f"{name}, cells of {venue.width:.0f} m, {venue.steps} steps: "
        f"{mean_minutes(result):.3f} minutes from arrival to seat, cost "
        f"{result['cost']:.3f}, within {100 * gap:.2f}% of the best, "
        f"{100 * too_fast(result):.1f}% of the walking too fast "
        f"({result['seconds']:.1f} s)"
    )
    assert np.abs(imbalance(venue, density, *flows, np)).max() < 1e-8
    assert density.min() >= 0
    assert (density.sum(axis=1) - venue.most).max() < 0.01 * jam
    assert result["excess"] < 0.01 * jam
    for flow, low, high in zip(flows, venue.low, venue.high):
        assert max((flow - high).max(), (low - flow).max()) < 0.01 * walking
    assert -1e-3 < gap < 0.03


def solve(name, tickets, turnstiles):
    result = None
    for level in levels:
        result = solve_level(Venue(*level, tickets, turnstiles), result)
        report(name, result)
    assert too_fast(result) < 0.05
    return result


# %% [markdown]
# ## Any Gate, or the One on the Ticket
# There are 80 turnstiles. In the first plan each gate has 20 of them, and any ticket is
# good for any gate. In the second, people have to use their own gate. In the third, the
# turnstiles are shared out like the tickets.
#
# The bridge is 8 metres wide, so at most 656 people a minute can cross it. That is only
# just more than the 625 a minute who arrive at it.
even = dict.fromkeys(gates, 20)
matched = {name: round(80 * share) for name, (share, _) in by_ticket.items()}
results = {}
for name, tickets, turnstiles in [
    ("Any gate", any_gate, even),
    ("By ticket", by_ticket, even),
    ("By ticket, turnstiles to match", by_ticket, matched),
]:
    results[name] = solve(name, tickets, turnstiles)

for name, result in results.items():
    late = people - seated(result)[-1].sum()
    use = ", ".join(f"{gate} {through(result, gate):.0f}" for gate in gates)
    print(f"{name}: {late:.0f} people miss the kick-off. Through the gates: {use}")
    busiest, limit = on_bridge(result).max(), 82 * (bridge[1] - bridge[0])
    print(f"  At most {busiest:.0f} a minute cross the bridge; it can take {limit:.0f}")
    assert busiest < 1.01 * limit

# %% [markdown]
# ## What Is a Turnstile Worth?
# The duals say what one more turnstile would save, for each gate. Solving again with
# two more at the South gate checks it. The cost is convex in the number of turnstiles,
# so the real saving is a little smaller than the prediction.
for name, result in results.items():
    worth = ", ".join(f"{gate} {60 * result['saving'][gate]:.1f}" for gate in gates)
    print(f"{name}: seconds saved per person by one more turnstile: {worth}")

now = results["By ticket"]
more = solve("Two more at the South gate", by_ticket, even | {"South": 22})
predicted, saved = 2 * now["saving"]["South"], now["cost"] - more["cost"]
print(f"The duals predict {60 * predicted:.1f} s less, and it is {60 * saved:.1f} s")
assert 0.7 * predicted < saved < 1.15 * predicted

# %% [markdown]
# ## Following the People
# The plan gives densities and flows. To see people, let dots arrive on the far bank and
# in the car parks, each with a ticket, and move them with the velocity of their own
# crowd where they are: its flow divided by its density in that cell. The speed at a
# face is interpolated only to the face opposite, and is zero at a wall. Each move goes
# along x first and then along y, so no dot ever cuts a corner or walks through a wall.
substeps = 30  # small moves in each step of the plan


def cells_of(venue, dots):
    return tuple(((dots + np.array(size)[:, None] / 2) / venue.width).astype(int))


def follow(result, num_dots=1500, seed=0):
    """Where each dot is after every small move, when it arrives, and its crowd."""
    venue, (density, *flows) = result["venue"], result["plan"]
    density = np.maximum(on_steps(density), 1e-3)
    flow_x, flow_y = pad(flows[0], -2, np), pad(flows[1], -1, np)

    rng = np.random.default_rng(seed)
    dots = []
    for at_x, at_y, share in arrivals.values():
        count = round(share * num_dots)
        middle, half = np.array([[at_x], [at_y]]), np.array([[12], [32]])
        dots.append(rng.uniform(middle - half, middle + half, (2, count)))
    dots = np.concatenate(dots, axis=1)
    arrival = rng.uniform(0, arriving, num_dots)
    shares = np.cumsum([share for share, _ in venue.tickets.values()])
    crowd = np.searchsorted(shares, (np.arange(num_dots) + 0.5) / num_dots)
    crowd = rng.permutation(crowd)

    move = venue.duration / substeps
    path = [dots]
    for small in range(venue.steps * substeps):
        step, dots = small // substeps, dots.copy()
        for axis, flow in enumerate([flow_x, flow_y]):
            x, y = cells_of(venue, dots)
            part = (dots[axis] + size[axis] / 2) / venue.width - (x, y)[axis]
            low = flow[step, crowd, x, y]
            high = flow[step, crowd, x + (axis == 0), y + (axis == 1)]
            most = 2 * walking * density[step, crowd, x, y]
            speed = (1 - part) * np.clip(low, -most, most)
            speed += part * np.clip(high, -most, most)
            speed /= density[step, crowd, x, y]
            dots[axis] += move * speed * (small * move >= arrival)
        path.append(dots)
    return np.array(path), arrival, crowd


def gate_used(venue, path):
    """The gate that each dot comes in through, or -1 if it never does."""
    inside = np.array([venue.zone[cells_of(venue, dots)] < OUTSIDE for dots in path])
    x, y = path[inside.argmax(axis=0), :, np.arange(path.shape[2])].T
    out = [side * (x, y)[axis] / (pitch[axis] + wall) for axis, side in gates.values()]
    return np.where(inside.any(axis=0), np.argmax(out, axis=0), -1)


walks = {name: follow(result) for name, result in results.items()}
for name, (path, _, crowd) in walks.items():
    venue = results[name]["venue"]
    assert all(venue.open[cells_of(venue, dots)].all() for dots in path)
    dots_seated = venue.seats[cells_of(venue, path[-1])].mean()
    share = seated(results[name])[-1].sum() / people
    print(
        f"{name}: {100 * dots_seated:.0f}% of the dots find a seat, "
        f"{100 * share:.0f}% of the people in the plan"
    )
    assert abs(dots_seated - share) < 0.05
    if len(venue.tickets) > 1:  # nobody comes in through a gate they have no ticket for
        used = gate_used(venue, path)
        assert np.all((used == crowd) | (used == -1))

# %% [markdown]
# ## Draw Them
# Each gate has a colour, and so do the people who use it. In the plans by ticket it is
# the gate on their ticket. Where any gate will do, it is the one they come in through,
# and grey for the few who do not.
colours = dict(West="#2a6fbb", East="#e08a1e", South="#8e44ad", North="#c0392b")
wall_colour = "0.25"


def set_up(axes, venue):
    half = venue.width / 2
    axes.add_patch(
        plt.Rectangle([-p for p in pitch], *(2 * p for p in pitch), color="#b9d8b0")
    )
    for low, high in [(-size[1] / 2, bridge[0]), (bridge[1], size[1] / 2)]:
        axes.add_patch(
            plt.Rectangle(
                (river[0], low), river[1] - river[0], high - low, color="#a9cce3"
            )
        )
    walls = []
    for axis, (high, gate) in enumerate(zip(venue.high, venue.gate)):
        inside = venue.open[1:] & venue.open[:-1]
        if axis == 1:
            inside = venue.open[:, 1:] & venue.open[:, :-1]
        for i, j in np.argwhere(inside & np.isfinite(high).all(axis=0)):
            x, y = venue.x[i, j], venue.y[i, j]
            line = [(x + half, y - half), (x + half, y + half)]
            if axis == 1:
                line = [(x - half, y + half), (x + half, y + half)]
            if gate[i, j]:
                axes.plot(*np.transpose(line), color=colours[gate[i, j]], lw=3)
            else:
                walls.append(line)
    axes.add_collection(LineCollection(walls, colors=wall_colour, linewidths=2))
    axes.set_xlim(-size[0] / 2, size[0] / 2)
    axes.set_ylim(-size[1] / 2, size[1] / 2)
    axes.set_aspect("equal")
    axes.set_xticks([])
    axes.set_yticks([])


figure, panels = plt.subplots(2, 2, figsize=(13, 8.6), layout="constrained")
maps, curves = panels.ravel()[:3], panels[1, 1]
for axes, (name, result) in zip(maps, results.items()):
    venue = result["venue"]
    set_up(axes, venue)
    density = result["plan"][0].sum(axis=1).mean(axis=0)
    shown = np.where(venue.zone >= CONCOURSE, density, np.nan)
    extent = np.ravel([(-s / 2, s / 2) for s in size])
    image = axes.imshow(
        shown.T, origin="lower", extent=extent, cmap="Reds", vmin=0, vmax=jam
    )
    axes.set_title(name)
label = "people per m², mean over time"
figure.colorbar(image, ax=panels[:, 0], label=label, location="left", shrink=0.5)
clock = np.linspace(0, minutes, levels[-1][1] + 1)
curves.plot(clock, people * np.minimum(clock / arriving, 1), color="0.5", ls="--")
curves.annotate("arrived", (4.2, 5800), color="0.4", ha="right")
for (name, result), colour in zip(results.items(), ["#3a9a5b", "#c0392b", "#2a6fbb"]):
    curves.plot(clock, seated(result).sum(axis=1), color=colour, label=name)
curves.set_xlabel("minutes")
curves.set_title("People in their seats")
curves.legend(frameon=False, loc="lower right")
curves.spines[["top", "right"]].set_visible(False)
figure.savefig("stadium_entry.png", dpi=100)

# %% [markdown]
# The animation shows the three plans side by side.
movie, panels = plt.subplots(1, 3, figsize=(16, 4.3), layout="constrained")
artists = []
for axes, (name, (path, arrival, crowd)) in zip(panels, walks.items()):
    venue = results[name]["venue"]
    set_up(axes, venue)
    gate = crowd if len(venue.tickets) > 1 else gate_used(venue, path)
    dot_colours = np.array([*colours.values(), "0.6"])[gate]  # -1 is the grey one
    dots = axes.scatter(*path[0], s=4, c=dot_colours, linewidths=0, zorder=3)
    axes.set_title(name)
    count = axes.set_xlabel(" ")
    artists.append((path, arrival, seated(results[name]).sum(axis=1), dots, count))

names = [f"{name} gate" for name in colours]
marks = [plt.Line2D([], [], marker="o", ls="", ms=5, color=c) for c in colours.values()]
movie.legend(marks, names, loc="outside lower center", ncols=4, frameon=False)

num_moving, hold = 150, 15  # frames, and how many to rest on the last one
times = np.concatenate([np.linspace(0, minutes, num_moving), np.full(hold, minutes)])


def draw(frame):
    time = times[frame]
    for path, arrival, in_seats, dots, count in artists:
        place = path[round(time / minutes * (len(path) - 1))]
        dots.set_offsets(np.where(arrival <= time, place, np.nan).T)
        number = np.interp(time, clock, in_seats)
        left = minutes - time
        count.set_text(f"{left:.0f} minutes to kick-off, {number:,.0f} in their seats")


animation = FuncAnimation(movie, draw, frames=len(times))
# Saved next to where the script runs; matplotlib writes GIFs with Pillow.
animation.save("stadium_entry.gif", writer=PillowWriter(fps=15), dpi=75)
print("Wrote stadium_entry.png and stadium_entry.gif")
plt.show()

# %%
