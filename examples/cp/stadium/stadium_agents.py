# %% [markdown]
# # The Same Crowd, One Person at a Time
# `stadium_entry.py` finds the best way to get 10,000 people into a stadium. Its crowd
# is a fluid that a perfect planner moves. This example puts 10,000 separate people in
# the same venue, and lets each of them decide. How close do they get to the plan?
#
# Everyone follows a few rules, over and over, a fifth of a second at a time:
#
# - Walk the quickest way to your gate, around the crowds that you can see.
# - Choose the turnstile that looks quickest, and change if another gets much better.
# - Slow down when somebody is close in front of you, and keep a little space.
# - Behind the turnstiles, walk to the nearest way into the stands.
#
# Nothing here is optimised, and Jaddle is not used. The venue, the tickets, the
# arrivals and the turnstiles' mean rate are those of the plan, and so is the mean
# walking speed. The rules for keeping distance are tuned so that the bridge can take
# as many people a minute as in the plan. What differs is what people do.
#
# This is not a safety or evacuation assessment either: the rules are simple, and are
# not fitted to measurements of real crowds.

# %%
import os

os.environ["OMP_NUM_THREADS"] = "1"  # the runs are spread over the cores instead

import multiprocessing
import time

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.ndimage import map_coordinates, minimum_filter, uniform_filter
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

# %% [markdown]
# ## The Numbers
# The first group is copied from `stadium_entry.py`, in metres and minutes. The second
# group is about people, in metres and seconds.
minutes, arriving = 15.0, 8.0
people = 10_000
jam = 4.0
walking = 4 * 82 / jam
per_turnstile = 660 / 60
size = np.array([384.0, 256.0])
pitch = np.array([64.0, 40.0])
stands, wall = 24.0, 40.0
gate_width, entrance_width = 32.0, 16.0
gates = {"West": (0, -1), "East": (0, 1), "South": (1, -1), "North": (1, 1)}
entrances = [[0.0], [-40.0, 0.0, 40.0]]
river = (-168.0, -144.0)
bridge = (-48.0, -40.0)
arrivals = {
    "bridge": (-180.0, -40.0, 0.5),
    "north car park": (148.0, 88.0, 0.3),
    "south car park": (148.0, -88.0, 0.2),
}
ticket_shares = [0.2, 0.2, 0.3, 0.3]  # West, East, South, North

mean_speed, speed_spread = walking / 60, 0.2  # metres per second
body = 0.40  # how close two people's middles get when they stand in a crowd
headway = 0.60  # seconds behind the person in front; sets how many can pass
push, reach = 2.0, 0.20  # how strongly people keep apart, and over what distance
sight = 1.2  # how far away people take notice of each other
service_spread = 0.4  # of the time at a turnstile, relative to its mean
step_up = 1.0  # how close to a free turnstile somebody has to be to take it
near_gate = 25.0  # from here people walk to one turnstile
tick = 0.2


# %% [markdown]
# ## Finding the Way
# Walls follow from the distance to the pitch: the stands end at 24 metres, and the
# outer wall is at 40. To find the way, the venue is cut into squares of 2 metres. The
# time to walk from each square to a gate comes from Dijkstra's algorithm, and people
# walk down its slope. A crowd makes a square slow to cross, as in the plan, and the
# times are computed again every 10 seconds, so people walk around a queue that is not
# theirs.
def from_pitch(place):
    """The distance to the pitch, and the direction away from it."""
    over = np.sign(place) * np.maximum(np.abs(place) - pitch, 0)
    distance = np.hypot(*over.T)
    return distance, over / np.maximum(distance, 1e-9)[:, None]


square = 2.0
shape = tuple((size / square).astype(int))
middles = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), axis=-1)
middles = (middles.reshape(-1, 2) + 0.5) * square - size / 2
away = from_pitch(middles)[0]
in_river = (middles[:, 0] > river[0]) & (middles[:, 0] < river[1])
in_river &= (middles[:, 1] < bridge[0]) | (middles[:, 1] > bridge[1])
outside, concourse = (away > wall) & ~in_river, (away > stands) & (away < wall)


class Ways:
    """The walking time to a goal from every square of a region."""

    def __init__(self, region, goals):
        self.region, self.goals = region, goals
        number = np.arange(region.size).reshape(shape)
        starts, ends, lengths = [], [], []
        for step in [(1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (2, -1), (1, 2), (1, -2)]:
            old, new = [], []
            for n, s in zip(shape, step):
                old.append(slice(max(-s, 0), n - max(s, 0)))
                new.append(slice(max(s, 0), n - max(-s, 0)))
            a, b = number[tuple(old)].ravel(), number[tuple(new)].ravel()
            # Every square that the line from a to b touches has to be free.
            free = region[a] & region[b]
            for part in ([0.25, 0.75] if max(np.abs(step)) > 1 else [0.5]):
                for nudge in (-0.1, 0.1):
                    at = middles[a] + square * (part * np.array(step) + nudge)
                    free &= region[squares(at)]
            starts.append(a[free])
            ends.append(b[free])
            lengths.append(np.full(free.sum(), square * np.hypot(*step)))
        self.ends = np.concatenate(starts), np.concatenate(ends)
        self.lengths = np.concatenate(lengths)

    def solve(self, slowness):
        """For each goal the time from every square, and the direction to walk in."""
        a, b = self.ends
        cost = self.lengths * (slowness[a] + slowness[b]) / 2
        graph = sp.csr_matrix((cost, (a, b)), shape=2 * (self.region.size,))
        times, directions = [], []
        for goal in self.goals:
            found = dijkstra(graph, directed=False, indices=goal, min_only=True)
            found = found.reshape(shape)
            # Let the slope next to a wall lead away from it.
            known = np.where(np.isfinite(found), found, 1e9)
            filled = np.minimum(known, minimum_filter(known, 3) + square / mean_speed)
            filled = np.minimum(filled, minimum_filter(filled, 3) + square / mean_speed)
            filled[filled > 1e8] = 0
            slope = np.stack(np.gradient(filled), axis=-1)
            length = np.linalg.norm(slope, axis=-1, keepdims=True)
            times.append(np.where(known < 1e8, known, np.inf).ravel())
            directions.append(-slope / np.maximum(length, 1e-9))
        return np.array(times), np.array(directions)


def squares(place):
    """The number of the square that each place is in."""
    x, y = np.clip((place + size / 2) / square, 0, np.array(shape) - 1).astype(int).T
    return x * shape[1] + y


def look_up(directions, which, place):
    """Interpolate the direction to walk in between the squares."""
    at = ((place + size / 2) / square - 0.5).T
    result = np.empty_like(place)
    for goal in np.unique(which):
        here = which == goal
        for axis in (0, 1):
            result[here, axis] = map_coordinates(
                directions[goal, ..., axis], at[:, here], order=1, mode="nearest"
            )
    return result


gate_axis, gate_side = np.array(list(gates.values())).T
gate_goals = []
for axis, side in gates.values():
    here = (np.abs(middles[:, 1 - axis]) < gate_width / 2) & outside
    here &= np.abs(side * middles[:, axis] - pitch[axis] - wall) < square
    gate_goals.append(np.flatnonzero(here))
stand_goal = np.zeros(len(middles), dtype=bool)
for axis in (0, 1):
    for middle in entrances[axis]:
        here = np.abs(middles[:, 1 - axis] - middle) < entrance_width / 2
        here &= np.abs(np.abs(middles[:, axis]) - pitch[axis] - stands) < square
        stand_goal |= here & concourse
to_gates = Ways(outside, gate_goals)
empty = np.full(len(middles), 1 / mean_speed)
free_times, free_directions = to_gates.solve(empty)
_, to_stands = Ways(concourse, [np.flatnonzero(stand_goal)]).solve(empty)


# %% [markdown]
# ## Walking
# This is the collision-free speed model (Tordeux, Chraibi and Seyfried, 2016). People
# turn a little away from those who are close, and then walk as fast as the gap in front
# of them allows. If somebody is in the way, they step around them, when that is faster.
def walk(place, wish, speed, rng):
    """The velocity of each person, who would like to walk in the direction `wish`."""
    pairs = cKDTree(place).query_pairs(sight, output_type="ndarray")
    one, two = np.concatenate([pairs, pairs[:, ::-1]]).T
    gap = place[two] - place[one]
    distance = np.maximum(np.hypot(*gap.T), 1e-6)
    force = -push * np.exp((body - distance) / reach) / distance
    direction = wish + 0.1 * rng.normal(size=wish.shape)  # nobody walks quite straight
    for axis in (0, 1):
        direction[:, axis] += np.bincount(one, force * gap[:, axis], len(place))
    direction /= np.maximum(np.hypot(*direction.T), 1e-9)[:, None]

    # Try that direction and some to its sides, and take the one that gets furthest.
    ahead = np.sum(direction[one] * gap, axis=1)
    aside = direction[one, 0] * gap[:, 1] - direction[one, 1] * gap[:, 0]
    room = np.maximum(distance - body, 0) / headway
    best, velocity = np.full(len(place), -1.0), np.zeros_like(place)
    for turn in np.radians([0, 35, -35, 70, -70]):
        cos, sin = np.cos(turn), np.sin(turn)
        blocks = cos * ahead + sin * aside > 0
        blocks &= np.abs(cos * aside - sin * ahead) < body
        most = speed.copy()
        np.minimum.at(most, one[blocks], room[blocks])
        better = most * cos > best + 0.05
        best[better] = (most * cos)[better]
        turned = direction @ np.array([[cos, sin], [-sin, cos]])
        velocity[better] = (turned * most[:, None])[better]
    return velocity


def at_entrance(place):
    """Who is straight in front of a way into the stands."""
    result = np.zeros(len(place), dtype=bool)
    for axis in (0, 1):
        for middle in entrances[axis]:
            near = np.abs(place[:, 1 - axis] - middle) < entrance_width / 2
            result |= near & (np.abs(place[:, axis]) > pitch[axis])
    return result


def keep_out(place, inside):
    """Move people back who have stepped into a wall or the river, in place."""
    margin = 0.2
    distance, outwards = from_pitch(place)
    fixed = np.where(inside, np.minimum(distance, wall - margin), distance)
    fixed = np.where(inside, fixed, np.maximum(distance, wall + margin))
    by_stands = inside & ~at_entrance(place)
    fixed = np.where(by_stands, np.maximum(fixed, stands + margin), fixed)
    place += (fixed - distance)[:, None] * outwards

    # In the river: go back to the nearest bank, or to the side of the bridge.
    x, y = place.T
    low, high = river[0] - margin, river[1] + margin
    south, north = bridge[0] + margin, bridge[1] - margin
    wet = (x > low) & (x < high) & ((y < south) | (y > north))
    to_x = np.where(x - low < high - x, low, high)
    to_y = np.clip(y, south, north)
    by_side = np.abs(to_y - y) < np.abs(to_x - x)
    y[wet & by_side] = to_y[wet & by_side]
    x[wet & ~by_side] = to_x[wet & ~by_side]
    np.clip(place, -size / 2 + margin, size / 2 - margin, out=place)


def time_the_bridge(seed=0, crowd=2000):
    """How many people a minute cross the bridge when a crowd waits to do so."""
    rng = np.random.default_rng(seed)
    place = rng.uniform([-size[0] / 2, -75], [river[0], -13], (crowd, 2))
    speed = np.clip(rng.normal(mean_speed, speed_spread, crowd), 0.7, 2.0)
    crossed = np.full(crowd, np.inf)
    which = np.full(crowd, 2)
    for number in range(round(240 / tick)):
        here = place[:, 0] < river[1] + 30
        wish = look_up(free_directions, which[here], place[here])
        place[here] += tick * walk(place[here], wish, speed[here], rng)
        keep_out(place, np.zeros(crowd, dtype=bool))
        new = (place[:, 0] > sum(river) / 2) & np.isinf(crossed)
        crossed[new] = number * tick
    crossed = np.sort(crossed)
    first, last = crowd // 5, 4 * crowd // 5
    return 60 * (last - first) / (crossed[last] - crossed[first])


# %% [markdown]
# ## At the Gate
# From 25 metres away, people pick the turnstile where they expect to be through first,
# from the length of its queue and the walk. Now and then they look again, and move if
# another one saves them 10 seconds. A turnstile lets the next person through when it is
# done with the one before. That takes a random time, with the mean of the plan.
#
# Which gate depends on the crowd:
#
# - `ticket`: the gate on the ticket.
# - `nearest`: any gate will do, and everyone takes the nearest.
# - `informed`: any gate will do, and people know on arrival how many are on their way
#   to each gate or queue there. They pick the gate where they expect to be in first.
def simulate(rule, turnstiles, seed, alike=False, watch=False):
    """Let everyone find their seat. With `alike`, all have the same speed, and all
    people take the same time at a turnstile."""
    rng = np.random.default_rng(seed)
    turnstiles = np.array([turnstiles[name] for name in gates])
    source = rng.choice(len(arrivals), people, p=[a[2] for a in arrivals.values()])
    middle = np.array([a[:2] for a in arrivals.values()])[source]
    place = middle + rng.uniform([-12, -32], [12, 32], (people, 2))
    arrival = np.sort(rng.uniform(0, 60 * arriving, people))
    speed = np.clip(rng.normal(mean_speed, speed_spread, people), 0.7, 2.0)
    if alike:
        speed[:] = mean_speed
    gate = rng.choice(4, people, p=ticket_shares)
    if rule == "nearest":
        gate = free_times[:, squares(place)].argmin(axis=0)

    # The turnstiles of all the gates in one list, with their place in the outer wall.
    of_gate = np.repeat(np.arange(4), turnstiles)
    front, back = np.empty((2, len(of_gate), 2))
    for g, n in enumerate(turnstiles):
        axis, side = gate_axis[g], gate_side[g]
        along = ((np.arange(n) + 0.5) / n - 0.5) * gate_width
        for points, offset in [(front, 0.3), (back, -0.6)]:
            points[of_gate == g, 1 - axis] = along
            points[of_gate == g, axis] = side * (pitch[axis] + wall + offset)
    service = 60 / per_turnstile
    ready = np.zeros(len(of_gate))
    spread = 1e-3 if alike else service_spread

    queue = np.full(people, -1)  # the turnstile that each person has picked
    inside, sat = np.zeros((2, people), dtype=bool)
    through, seated = np.full((2, people), np.inf)
    frames = [place.astype(np.float32)]
    num_ticks = round(60 * minutes / tick)
    for number in range(num_ticks):
        now = number * tick
        come = np.searchsorted(arrival, now, side="right")
        if number % round(10 / tick) == 0:
            standing = place[:come][~inside[:come]]
            count = np.bincount(squares(standing), minlength=len(middles))
            near = uniform_filter(count.reshape(shape) / square**2, 3, mode="constant")
            space = uniform_filter(outside.reshape(shape) * 1.0, 3, mode="constant")
            crowded = (near / np.maximum(space, 0.1)).ravel()
            slowness = empty / np.maximum(1 - crowded / jam, 0.1)
            _, directions = to_gates.solve(slowness)
        if rule == "informed":
            new = np.flatnonzero(arrival[:come] > now - tick)
            waiting = np.bincount(gate[:come][np.isinf(through[:come])], minlength=4)
            for person in new:
                walk_there = free_times[:, squares(place[[person]])[0]]
                wait = waiting / (turnstiles / service)
                gate[person] = np.argmin(np.maximum(walk_there, wait))

        here = np.flatnonzero(~sat[:come])
        if len(here) == 0:
            continue
        out = here[~inside[here]]

        # Pick a turnstile, or look again once in 10 seconds.
        ends = np.zeros((len(out), 2))
        ends[np.arange(len(out)), gate_axis[gate[out]]] = 1
        middle = ends * (gate_side[gate[out]] * (pitch[gate_axis[gate[out]]] + wall))[
            :, None
        ]
        is_near = np.hypot(*(place[out] - middle).T) < near_gate
        look = is_near & ((queue[out] < 0) | (rng.random(len(out)) < tick / 10))
        in_line = np.bincount(queue[out][queue[out] >= 0], minlength=len(of_gate))
        for person in out[look]:
            options = np.flatnonzero(of_gate == gate[person])
            to_front = np.hypot(*(front[options] - place[person]).T)
            wait = service * in_line[options]
            old = queue[person]
            if old >= 0:
                same = out[queue[out] == old]
                own = np.hypot(*(front[old] - place[person]))
                before = np.hypot(*(front[old] - place[same]).T) < own
                wait[options == old] = service * before.sum() - 10
            choice = options[np.argmin(np.maximum(wait, 0) + to_front / speed[person])]
            if old >= 0:
                in_line[old] -= 1
            queue[person] = choice
            in_line[choice] += 1

        # Where everyone would like to go.
        wish = np.empty((len(here), 2))
        lined_up, walks_in = queue[here] >= 0, inside[here]
        far = ~lined_up & ~walks_in
        wish[far] = look_up(directions, gate[here[far]], place[here[far]])
        if walks_in.any():
            inner = here[walks_in]
            way = look_up(to_stands, np.zeros(len(inner), int), place[inner])
            straight = at_entrance(place[inner])
            way[straight] = -from_pitch(place[inner[straight]])[1]
            wish[walks_in] = way
        at_line = lined_up & ~walks_in
        to_front = front[queue[here[at_line]]] - place[here[at_line]]
        away = np.maximum(np.hypot(*to_front.T), 0.2)
        wish[at_line] = to_front / away[:, None]

        moved = place[here] + tick * walk(place[here], wish, speed[here], rng)
        keep_out(moved, inside[here])
        place[here] = moved

        # A turnstile that is free takes the nearest person with a ticket for its gate,
        # even if they had their eye on the next one.
        line = here[at_line]
        free = np.flatnonzero(ready <= now)
        goes, which = np.empty((2, 0), dtype=int)
        if len(line) and len(free):
            away = np.hypot(*(front[free][:, None] - place[line]).transpose(2, 0, 1))
            away[of_gate[free][:, None] != gate[line]] = np.inf
            nearest = away.argmin(axis=1)
            can = away[np.arange(len(free)), nearest] < step_up
            goes, first = np.unique(line[nearest[can]], return_index=True)
            which = free[can][first]
        place[goes], inside[goes], through[goes] = back[which], True, now
        time_taken = rng.gamma(spread**-2, service * spread**2, len(which))
        ready[which] = np.maximum(ready[which], now - tick) + time_taken

        inner = here[inside[here]]
        arrived = inner[from_pitch(place[inner])[0] < stands]
        sat[arrived], seated[arrived] = True, now
        if watch and (number + 1) % round(6 / tick) == 0:
            frames.append(place.astype(np.float32))
    return dict(
        arrival=arrival,
        gate=gate,
        speed=speed,
        through=through,
        seated=seated,
        source=source,
        path=np.array(frames) if watch else None,
    )


# %% [markdown]
# ## A Floor That Nobody Can Beat
# Suppose that nobody is ever in anyone's way, everybody walks at the mean speed, and
# the turnstiles never stand still while somebody waits. What is left is the walk and a
# perfect queue at each gate. No plan and no crowd with that speed can do better, so
# this checks both models. The walk is made 3% shorter, as the squares make it a little
# too long.
concourse_walk = (wall - stands) / mean_speed  # in a straight line


def floor(turnstiles, sample=200_000):
    """The least mean time to a seat, in minutes, when people have to use their gate."""
    rng = np.random.default_rng(0)
    source = rng.choice(len(arrivals), sample, p=[a[2] for a in arrivals.values()])
    middle = np.array([a[:2] for a in arrivals.values()])[source]
    place = middle + rng.uniform([-12, -32], [12, 32], (sample, 2))
    arrival = rng.uniform(0, 60 * arriving, sample)
    gate = rng.choice(4, sample, p=ticket_shares)
    at_gate = arrival + 0.97 * free_times[gate, squares(place)]
    total = 0
    for g, name in enumerate(gates):
        come = np.sort(at_gate[gate == g])
        turn = np.arange(len(come)) * people / sample * 60
        turn /= turnstiles[name] * per_turnstile
        done = np.maximum.accumulate(come - turn) + turn + concourse_walk
        total += np.minimum(done, 60 * minutes).sum()
    return (total - arrival.sum()) / sample / 60


# %% [markdown]
# ## Let Them Loose
# Chance plays a part now: where people come from, their speed, their time at the
# turnstile. So each case runs five times, on several cores at once.
even = dict.fromkeys(gates, 20)
matched = {name: round(80 * share) for name, share in zip(gates, ticket_shares)}
cases = {
    "Any gate, people take the nearest": ("nearest", even),
    "Any gate, people know the queues": ("informed", even),
    "By ticket": ("ticket", even),
    "By ticket, turnstiles to match": ("ticket", matched),
}
# The mean minutes from arrival to seat and how many are late, from `stadium_entry.py`.
planned = {
    "Any gate, people take the nearest": (3.36, 0),
    "Any gate, people know the queues": (3.36, 0),
    "By ticket": (4.33, 439),
    "By ticket, turnstiles to match": (4.03, 0),
}
num_seeds = 5


def run(job):
    name, seed, alike = job
    return simulate(*cases[name], seed, alike, watch=seed == 0 and not alike)


def mean_minutes(result):
    """The mean time from arrival to seat, or to the kick-off for the late ones."""
    end = np.minimum(result["seated"], 60 * minutes)
    return (end - result["arrival"]).mean() / 60


jobs = [(name, seed, False) for seed in range(num_seeds) for name in cases]
jobs += [(name, 0, True) for name in list(cases)[2:]]
if __name__ == "__main__":
    start = time.time()
    rates = [time_the_bridge(seed) for seed in range(2)]
    limit = 82 * (bridge[1] - bridge[0])
    print(f"The bridge takes {np.mean(rates):.0f} a minute; in the plan {limit:.0f}")
    assert abs(np.mean(rates) / limit - 1) < 0.05
    with multiprocessing.get_context("fork").Pool(min(6, os.cpu_count())) as pool:
        results = dict(zip(jobs, pool.map(run, jobs, chunksize=1)))
    print(f"{len(jobs)} runs took {time.time() - start:.0f} s")

    for name, (rule, turnstiles) in cases.items():
        runs = [results[name, seed, False] for seed in range(num_seeds)]
        means = [mean_minutes(r) for r in runs]
        late = [np.isinf(r["seated"]).sum() for r in runs]
        best, best_late = planned[name]
        print(
            f"{name}: {np.mean(means):.2f} minutes to a seat ({min(means):.2f} to "
            f"{max(means):.2f}), {np.mean(late):.0f} late ({min(late)} to "
            f"{max(late)}). The plan: {best:.2f} minutes, {best_late} late"
        )
        for g, gate_name in enumerate(gates):
            for r in runs:  # no turnstile is faster than it can be, but for chance
                times = r["through"][(r["gate"] == g) & np.isfinite(r["through"])]
                most = np.histogram(times, np.arange(0, 60 * minutes + 1, 60))[0].max()
                assert most < 1.15 * turnstiles[gate_name] * per_turnstile
        for r in runs:  # nobody gets stuck behind the turnstiles
            just_in = r["through"] > 60 * (minutes - 2)
            assert np.all(np.isfinite(r["seated"]) | just_in)
        if rule == "ticket":
            least, alike = floor(turnstiles), results[name, 0, True]
            print(
                f"  Nobody in anyone's way: {least:.2f} minutes. All people alike: "
                f"{mean_minutes(alike):.2f} minutes"
            )
            assert least < min(best, mean_minutes(alike), *means)

# %% [markdown]
# ## Draw Them
# Each person has the colour of the gate that they are walking to.
colours = np.array(["#2a6fbb", "#e08a1e", "#8e44ad", "#c0392b"])


def outline(distance):
    """The line at this distance from the pitch."""
    angle = np.linspace(0.01, 0.01 + 2 * np.pi, 400)  # never exactly along an axis
    round_corner = distance * np.stack([np.cos(angle), np.sin(angle)])
    return round_corner + pitch[:, None] * np.sign(round_corner)


def set_up(axes, title):
    axes.add_patch(plt.Rectangle(-pitch, *(2 * pitch), color="#b9d8b0"))
    for low, high in [(-size[1] / 2, bridge[0]), (bridge[1], size[1] / 2)]:
        corner, width = (river[0], low), river[1] - river[0]
        axes.add_patch(plt.Rectangle(corner, width, high - low, color="#a9cce3"))
    axes.plot(*outline(stands), color="0.7", lw=1)
    axes.plot(*outline(wall), color="0.25", lw=1.5)
    for colour, (axis, side) in zip(colours, gates.values()):
        ends = np.empty((2, 2))
        ends[axis] = side * (pitch[axis] + wall)
        ends[1 - axis] = -gate_width / 2, gate_width / 2
        axes.plot(*ends, color=colour, lw=4)
    axes.set(xlim=(-size[0] / 2, size[0] / 2), ylim=(-size[1] / 2, size[1] / 2))
    axes.set(aspect="equal", xticks=[], yticks=[], title=title)


if __name__ == "__main__":
    clock = np.linspace(0, minutes, 301)
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(13, 4.6), layout="constrained", width_ratios=[1.2, 1]
    )
    left.plot(clock, people * np.minimum(clock / arriving, 1), color="0.5", ls="--")
    left.annotate("arrived", (4.2, 5800), color="0.4", ha="right")
    lines = ["#7f8c8d", "#3a9a5b", "#c0392b", "#2a6fbb"]
    for name, colour in zip(cases, lines):
        for seed in range(num_seeds):
            sat_down = np.sort(results[name, seed, False]["seated"]) / 60
            count = np.searchsorted(sat_down, clock, side="right")
            left.plot(clock, count, color=colour, lw=1, label=None if seed else name)
    left.set(title="People in their seats, five runs each", xlabel="minutes")
    left.legend(frameon=False, loc="upper left", fontsize=8)
    rows = np.arange(len(cases))
    average = [
        np.mean([mean_minutes(results[name, seed, False]) for seed in range(num_seeds)])
        for name in cases
    ]
    best = [planned[name][0] for name in cases]
    for row, values, colour, label in [
        (rows - 0.2, best, "#b0b7bf", "the best plan"),
        (rows + 0.2, average, "#2c3e50", "people who decide for themselves"),
    ]:
        bars = right.barh(row, values, height=0.38, color=colour, label=label)
        right.bar_label(bars, fmt="%.2f", padding=3)
    right.set_yticks(rows, [name.replace(", ", ",\n") for name in cases])
    right.invert_yaxis()
    right.set(title="Mean minutes from arrival to seat", xlim=(0, 1.15 * max(average)))
    below = (0.5, -0.06)
    right.legend(frameon=False, loc="upper center", bbox_to_anchor=below, ncols=2)
    for axes in (left, right):
        axes.spines[["top", "right"]].set_visible(False)
    figure.savefig("stadium_agents.png", dpi=100)

    # The animation shows the first run of each case.
    movie, panels = plt.subplots(2, 2, figsize=(12, 8.6), layout="constrained")
    artists = []
    for axes, name in zip(panels.ravel(), cases):
        result = results[name, 0, False]
        set_up(axes, name)
        shade = colours[result["gate"]]
        place = result["path"][0].T
        dots = axes.scatter(*place, s=1.5, c=shade, linewidths=0, zorder=3)
        artists.append((result, dots, axes.set_xlabel(" ")))

    def draw(frame):
        number = min(frame, round(10 * minutes))  # and rest on the last one
        now = 6 * number
        for result, dots, text in artists:
            # Once they are seated, people are not drawn.
            shown = (result["arrival"] <= now) & (result["seated"] > now)
            dots.set_offsets(np.where(shown[:, None], result["path"][number], np.nan))
            sitting = np.sum(result["seated"] <= now)
            to_go = f"{minutes - now / 60:.0f} minutes to kick-off"
            text.set_text(f"{to_go}, {sitting:,} in their seats")

    animation = FuncAnimation(movie, draw, frames=round(10 * minutes) + 15)
    animation.save("stadium_agents.gif", writer=PillowWriter(fps=15), dpi=70)
    print("Wrote stadium_agents.png and stadium_agents.gif")
    plt.show()

# %%
