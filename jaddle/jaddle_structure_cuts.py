"""Cuts from structure that spans many rows, after ideas in popso
(https://github.com/gozwei/popso, Apache-2.0); written anew here.

* ``CancelAggregation``: rows summed so that their continuous columns cancel,
  then c-MIR and cover cuts from the integer knapsack that is left.
* ``Dicut``: in single-commodity networks whose arcs are opened by binaries,
  the demand of a node set needs enough of the arcs into it open.
* ``NetworkCutSets``: in (multi-commodity) flow networks with integer
  capacities, c-MIR cuts from the flow rows of a node set plus the capacity
  rows of the arcs into it.

Each separator is built over a ``MIP`` and a box that holds for every feasible
point, and called with an LP point ``x``; it returns
``(family, idx, coef, rhs)`` with ``coef · x[idx] <= rhs``. All rows below are
``a · x <= b`` (the first ``n_eq`` hold with equality).
"""

import collections
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

# Larger models are left alone: the detection and the sums are Python loops.
_MAX_NNZ = 500_000
# A summed base inequality longer than this is not rounded.
_MAX_BASE_NNZ = 10_000
_MIN_VIOLATION = 1e-4


def _native_dicut():
    """The Rust separator (``rust/src/dicut.rs``), or ``None``."""
    try:
        from jaddle._native import dicut
    except ImportError:
        return None
    return dicut


def _efficacy(idx, coef, rhs, x):
    norm = np.linalg.norm(coef)
    return (coef @ x[idx] - rhs) / norm if norm > 0 else 0.0


class _Rows:
    def __init__(self, mip, lower, upper, is_int):
        self.A = sp.csr_matrix(mip.A, dtype=np.float64, copy=True)
        self.A.sum_duplicates()
        self.A.eliminate_zeros()
        self.b = np.asarray(mip.b, np.float64)
        self.n_eq = int(mip.n_eq)
        self.m, self.n = self.A.shape
        self.lower = np.asarray(lower, np.float64)
        self.upper = np.asarray(upper, np.float64)
        self.is_int = np.asarray(is_int, bool)
        self.is_binary = self.is_int & (self.lower == 0) & (self.upper == 1)
        self.cont = ~self.is_int & (self.upper > self.lower)

    def row(self, r):
        s, e = self.A.indptr[r], self.A.indptr[r + 1]
        return self.A.indices[s:e], self.A.data[s:e]

    def sum(self, rows, weights):
        """``Σ weight · row`` as ``(idx, a, b)``."""
        idx = np.concatenate([self.row(r)[0] for r in rows])
        val = np.concatenate([w * self.row(r)[1] for r, w in zip(rows, weights)])
        scale = np.abs(val).max(initial=1.0)
        cols, inverse = np.unique(idx, return_inverse=True)
        a = np.bincount(inverse, val, minlength=cols.size)
        keep = a != 0.0
        cols, a = cols[keep], a[keep]
        b = float(np.dot(weights, self.b[rows]))
        # Roundoff left of a cancelled term moves to the right side at the
        # column's bound, which only weakens the row.
        tiny = np.abs(a) <= 1e-10 * scale
        if tiny.any():
            bound = np.where(a[tiny] > 0, self.lower[cols[tiny]], self.upper[cols[tiny]])
            if not np.isfinite(bound).all():
                return None
            b -= float(a[tiny] @ bound)
            cols, a = cols[~tiny], a[~tiny]
        return cols, a, b


class _Separator:
    family = None
    # Calls without a cut after which the separator stops.
    patience = 4

    def __init__(self, rows, variable_bounds=None):
        self.rows = rows
        self.variable_bounds = variable_bounds
        self.idle = 0

    def __call__(self, x):
        if self.idle >= self.patience:
            return []
        x = np.asarray(x, np.float64)
        best = {}
        for idx, coef, rhs in self.separate(x):
            if _efficacy(idx, coef, rhs, x) >= _MIN_VIOLATION:
                key = (idx.tobytes(), coef.tobytes(), float(rhs))
                best[key] = (self.family, idx, coef, float(rhs))
        self.idle = 0 if best else self.idle + 1
        return list(best.values())

    def round_base(self, idx, a, b, x, covers=True):
        """c-MIR and cover cuts from ``a · x[idx] <= b``."""
        from jaddle.jaddle_mip import cmir_cut, cover_cuts

        r = self.rows
        if idx.size == 0 or idx.size > _MAX_BASE_NNZ or not r.is_int[idx].any():
            return []
        cut = cmir_cut(
            idx, a, b, x, r.lower, r.upper, r.is_int,
            variable_bounds=self.variable_bounds,
        )
        cuts = [] if cut is None else [cut]
        if covers:
            cuts += cover_cuts(idx, a, b, x, r.lower, r.upper, r.is_binary)
        return cuts


# ---------------------------------------------------------------- cancelling
class CancelAggregation(_Separator):
    """Rows are joined where a continuous column lies in exactly two of them,
    which fixes the ratio of their multipliers. Rows with proportional
    continuous parts (the least and the most of one item) are one node, whose
    side is chosen by the multiplier's sign."""

    family = "cancelagg"
    # Cheap, and its knapsacks are often violated only once other cuts have
    # moved the LP point: never stop.
    patience = float("inf")

    def __init__(self, rows, variable_bounds=None):
        super().__init__(rows, variable_bounds)
        nodes = {}
        for r in range(rows.m):
            idx, a = rows.row(r)
            c = rows.cont[idx]
            # x <= u·y rows are variable bounds, not rows to sum.
            if not c.any() or (idx.size == 2 and c.sum() == 1):
                continue
            cols, vals = idx[c], a[c]
            order = np.argsort(cols)
            cols, vals = cols[order], vals[order]
            scale = float(vals[0])
            key = (cols.tobytes(), np.round(vals / scale, 12).tobytes())
            node = nodes.setdefault(key, (cols, vals / scale, []))
            node[2].append((r, scale))
        self.nodes = list(nodes.values())
        self.in_nodes = collections.defaultdict(list)
        for v, (cols, vals, _) in enumerate(self.nodes):
            for j, value in zip(cols.tolist(), vals.tolist()):
                self.in_nodes[j].append((v, value))
        self.links = [[] for _ in self.nodes]
        for occurrences in self.in_nodes.values():
            if len(occurrences) == 2:
                (u, au), (w, aw) = occurrences
                self.links[u].append((w, -au / aw))
                self.links[w].append((u, -aw / au))
        # Without a link there is nothing to sum.
        self.applies = any(self.links)

    def pick(self, v, mu, slack):
        """The tightest row of node ``v`` that may be taken ``mu`` times its
        continuous part, as ``(row, weight)``."""
        choices = [
            (slack[r] / abs(scale), r, mu / scale)
            for r, scale in self.nodes[v][2]
            if r < self.rows.n_eq or mu / scale > 0
        ]
        if not choices:
            return None
        _, r, weight = min(choices)
        return r, weight

    def separate(self, x):
        if not self.applies:
            return []
        slack = self.rows.b - self.rows.A @ x
        cuts = []
        for sign in (1.0, -1.0):
            seen = np.zeros(len(self.nodes), bool)
            for seed in range(len(self.nodes)):
                if seen[seed] or not self.links[seed]:
                    continue
                first = self.pick(seed, sign, slack)
                if first is None:
                    continue
                seen[seed] = True
                chosen, queue = [first], collections.deque([(seed, sign)])
                while queue:
                    u, mu = queue.popleft()
                    for w, ratio in self.links[u]:
                        if seen[w]:
                            continue
                        picked = self.pick(w, mu * ratio, slack)
                        if picked is not None:
                            seen[w] = True
                            chosen.append(picked)
                            queue.append((w, mu * ratio))
                if len(chosen) < 2:
                    continue
                base = self.rows.sum(
                    np.array([r for r, _ in chosen]), np.array([w for _, w in chosen])
                )
                if base is not None:
                    cuts += self.round_base(*base, x)
        return cuts


# ------------------------------------------------------------------ networks
def _flow_rows(rows):
    """Rows on continuous columns ``>= 0`` only, all of one magnitude, as
    ``{row: magnitude}``."""
    found = {}
    for r in range(rows.m):
        idx, a = rows.row(r)
        if idx.size == 0 or not rows.cont[idx].all() or (rows.lower[idx] < 0).any():
            continue
        magnitude = abs(a[0])
        if np.all(np.abs(a) == magnitude):
            found[r] = float(magnitude)
    return found


def _orient(rows, flow):
    """Orientations of the flow rows such that each column has ``+1`` (leaves)
    in one row and ``-1`` (enters) in at most one other. An equation may take
    either sign, an inequality only ``+1``. Columns in more than two rows drop
    the longest of them. Returns ``(components, ends)``: each component a
    ``{row: sign}``, and ``ends[j] = [(row, ±1.0 before orientation)]``."""
    flow = dict(flow)

    def ends_of():
        ends = collections.defaultdict(list)
        for r in flow:
            idx, a = rows.row(r)
            for j, value in zip(idx.tolist(), a.tolist()):
                ends[j].append((r, 1.0 if value > 0 else -1.0))
        return ends

    ends = ends_of()
    crowded = {j: [r for r, _ in at] for j, at in ends.items() if len(at) > 2}
    if crowded:
        # In passes, each over the columns still in more than two rows.
        size = {r: rows.row(r)[0].size for r in flow}
        while crowded:
            drop = {max(at, key=size.__getitem__) for at in crowded.values()}
            for r in drop:
                del flow[r]
            left = ((j, [r for r in at if r not in drop]) for j, at in crowded.items())
            crowded = {j: at for j, at in left if len(at) > 2}
        ends = ends_of()
    links = collections.defaultdict(list)
    for occurrences in ends.values():
        if len(occurrences) == 2:
            (r, s), (q, t) = occurrences
            # sign[r]·s = -sign[q]·t
            links[r].append((q, -s * t))
            links[q].append((r, -s * t))
    components, seen = [], set()
    for seed in flow:
        if seed in seen:
            continue
        sign, queue, consistent = {seed: 1.0}, [seed], True
        for r in queue:
            for q, ratio in links[r]:
                if q not in sign:
                    sign[q] = sign[r] * ratio
                    queue.append(q)
                elif sign[q] != sign[r] * ratio:
                    consistent = False
        seen.update(sign)
        if consistent:
            components.append(sign)
    return components, ends


# ---------------------------------------------------------------------- dicut
class Dicut(_Separator):
    """For a node set ``S`` and sinks ``K`` in it, with ``D`` = demand of ``K``
    less the supply in ``S``:
    ``Σ_{A1} x_a + Σ_{A2} min(u_a, D_a)·y_a >= D`` over the arcs into ``S``,
    ``D_a`` the demand of ``K`` reachable from the head of ``a`` inside ``S``.
    One maximum flow per sink finds the sets, and (natively, with ``grow``)
    each sink's set grown to ``grow`` nodes by the node that sends it most."""

    family = "dicut"
    max_sinks = 200  # without the native separator
    grow = 0
    seconds = 10.0  # of one native call, over all networks

    def __init__(self, rows, variable_bounds=None):
        super().__init__(rows, variable_bounds)
        switch = {}  # arc column -> (binary, capacity)
        for r in range(rows.m):
            idx, a = rows.row(r)
            if idx.size != 2 or rows.b[r] != 0 or r < rows.n_eq:
                continue
            for k in (0, 1):
                j, y = int(idx[k]), int(idx[1 - k])
                if rows.cont[j] and rows.is_binary[y] and a[k] > 0 and a[1 - k] < 0:
                    u = min(-a[1 - k] / a[k], rows.upper[j])
                    if j not in switch or u < switch[j][1]:
                        switch[j] = (y, float(u))
        self.networks = []
        if not switch:
            self.idle = self.patience
            return
        flow = _flow_rows(rows)
        components, ends = _orient(rows, flow)
        for sign in components:
            directions = [sign]
            # All equations: the reversed network is one too.
            if all(r < rows.n_eq for r in sign):
                directions.append({r: -s for r, s in sign.items()})
            elif any(r >= rows.n_eq and s < 0 for r, s in sign.items()):
                directions = [{r: -s for r, s in sign.items()}]
                if any(r >= rows.n_eq and s < 0 for r, s in directions[0].items()):
                    continue
            for direction in directions:
                network = self.network(direction, flow, ends, switch)
                if network is not None:
                    self.networks.append(network)
        if not self.networks:
            self.idle = self.patience

    def network(self, sign, flow, ends, switch):
        rows = self.rows
        order = list(sign)
        node = {r: v for v, r in enumerate(order)}
        n = len(order)
        # sign·row/magnitude: out - in <= sign·b/magnitude, so
        # in - out >= demand = -sign·b/magnitude.
        demand = np.array([-sign[r] * rows.b[r] / flow[r] for r in order])
        if not (demand > 1e-9).any():
            return None
        arcs = {}  # column -> [tail, head], n = outside
        for r in order:
            for j in rows.row(r)[0].tolist():
                arc = arcs.setdefault(j, [n, n])
                for q, s in ends[j]:
                    if q == r:
                        arc[0 if sign[r] * s > 0 else 1] = node[r]
        columns = np.array(sorted(arcs), np.int64)
        if not any(j in switch for j in columns.tolist()):
            return None
        tail = np.array([arcs[j][0] for j in columns.tolist()], np.int64)
        head = np.array([arcs[j][1] for j in columns.tolist()], np.int64)
        y = np.array([switch.get(j, (-1, 0.0))[0] for j in columns.tolist()], np.int64)
        u = np.array(
            [switch[j][1] if j in switch else np.inf for j in columns.tolist()]
        )
        return n, demand, columns, tail, head, y, u

    def cut(self, network, x, inside, sinks):
        """The cut of node set ``inside`` (a mask over the nodes and the
        outside, which is never in it) for ``sinks``."""
        n, demand, columns, tail, head, y, u = network
        supply = np.maximum(-demand[inside[:n]], 0).sum()
        D = demand[sinks].sum() - supply
        if D <= 1e-9:
            return None
        into = np.flatnonzero(inside[head] & ~inside[tail])
        if into.size == 0:
            return None
        within = inside[head] & inside[tail]
        graph = sp.csr_matrix(
            (np.ones(within.sum()), (tail[within], head[within])), shape=(n + 1, n + 1)
        )
        wanted = np.zeros(n + 1)
        wanted[sinks] = demand[sinks]
        reachable = {
            v: wanted[breadth_first_order(graph, v, return_predecessors=False)].sum()
            for v in np.unique(head[into]).tolist()
        }
        coef = np.where(
            y[into] >= 0,
            np.minimum(u[into], [reachable[v] for v in head[into].tolist()]),
            0.0,
        )
        # Ties go to the binary. An unused arc (0 either way) is one: with its
        # flow in the cut the LP would just use that arc next, at no charge
        # for opening it.
        switched = (y[into] >= 0) & (
            coef * x[np.maximum(y[into], 0)] <= x[columns[into]] + 1e-12 * D
        )
        flows = columns[into][~switched]
        idx = np.concatenate([flows, y[into][switched]])
        val = np.concatenate([-np.ones(flows.size), -coef[switched]])
        idx, inverse = np.unique(idx, return_inverse=True)
        val = np.bincount(inverse, val, minlength=idx.size)
        keep = val != 0
        if not keep.any():
            return None
        return idx[keep].astype(np.int64), val[keep], -float(D)

    def separate(self, x):
        native = _native_dicut()
        if native is None:
            return self.separate_python(x)
        cuts, ends = [], time.perf_counter() + self.seconds
        for n, demand, columns, tail, head, y, u in self.networks:
            left = ends - time.perf_counter()
            if left <= 0:
                break
            opened = np.where(y >= 0, x[np.maximum(y, 0)], 0.0)
            ptr, arcs, coef, rhs = native.separate(
                demand, tail, head, y >= 0, u, x[columns], opened, self.grow, left
            )
            if rhs.size == 0:
                continue
            # Arcs of one binary add up.
            col = np.where(coef > 0, y[arcs], columns[arcs])
            rows = sp.csr_matrix(
                (np.where(coef > 0, -coef, -1.0), col, ptr), shape=(rhs.size, x.size)
            )
            rows.sum_duplicates()
            for k in range(rhs.size):
                s, e = rows.indptr[k], rows.indptr[k + 1]
                cuts.append(
                    (rows.indices[s:e].astype(np.int64), rows.data[s:e], -float(rhs[k]))
                )
        return cuts

    def separate_python(self, x):
        cuts, budget = [], self.max_sinks
        for network in self.networks:
            n, demand, columns, tail, head, y, u = network
            source = n  # supplies and the outside
            sinks = np.flatnonzero(demand > 1e-9)
            sinks = sinks[np.argsort(-demand[sinks])][:budget]
            budget -= sinks.size
            flows = np.maximum(x[columns], 0)
            opened = np.where(y >= 0, x[np.maximum(y, 0)], 0.0)
            supplies = np.flatnonzero(demand < 0)
            done = set()
            for t in sinks.tolist():
                need = demand[t]
                capacity = np.where(
                    y >= 0, np.minimum(flows, np.minimum(u, need) * opened), flows
                )
                scale = 1e6 / need
                start = np.concatenate([tail, np.full(supplies.size, source)])
                stop = np.concatenate([head, supplies])
                units = np.concatenate([capacity, -demand[supplies]])
                units = np.minimum(np.rint(units * scale), 2e6).astype(np.int32)
                real = (start != stop) & (units > 0) & (stop != source)
                graph = sp.csr_matrix(
                    (units[real], (start[real], stop[real])), shape=(n + 1, n + 1)
                )
                result = maximum_flow(graph, source, t)
                if result.flow_value >= 1e6 * (1 - 1e-6):
                    continue
                residual = (graph - result.flow).tocsr()
                residual.data = np.maximum(residual.data, 0)
                residual.eliminate_zeros()
                # The two ends of the minimum cuts: nearest to t, farthest.
                near = np.zeros(n + 1, bool)
                near[breadth_first_order(residual.T.tocsr(), t, return_predecessors=False)] = True
                far = np.ones(n + 1, bool)
                far[breadth_first_order(residual, source, return_predecessors=False)] = False
                for inside in (near, far):
                    inside[source] = False
                    if not inside[t] or (inside.tobytes(), t) in done:
                        continue
                    done.add((inside.tobytes(), t))
                    for chosen in (np.array([t]), sinks[inside[sinks]]):
                        cut = self.cut(network, x, inside, chosen)
                        if cut is not None:
                            cuts.append(cut)
        return cuts


# ----------------------------------------------------------- network cut-sets
class NetworkCutSets(_Separator):
    """Flow rows grouped into commodities and nodes through the capacity rows
    ``Σ flow − Σ c·y <= e`` (``y`` integer), after SCIP's mcf separator."""

    family = "netcut"
    max_sets = 400

    def __init__(self, rows, variable_bounds=None):
        super().__init__(rows, variable_bounds)
        self.arcs = []  # (capacity row, {node: net coefficient sign})
        flow = _flow_rows(rows)
        flow = {r: c for r, c in flow.items() if rows.row(r)[0].size >= 2}
        components, ends = _orient(rows, flow)
        sign = {r: s for component in components for r, s in component.items()}
        commodity = {r: k for k, component in enumerate(components) for r in component}
        if len(sign) < 2:
            self.idle = self.patience
            return
        capacity = {}  # flow column -> (flows in row, row, coefficient)
        for r in range(rows.n_eq, rows.m):
            idx, a = rows.row(r)
            ints = rows.is_int[idx]
            if not ints.any() or ints.all() or not np.all(a[ints] < 0):
                continue
            if not np.all(a[~ints] > 0):
                continue
            flows = [(int(j), float(v)) for j, v in zip(idx[~ints], a[~ints]) if j in ends]
            for j, v in flows:
                if j not in capacity or len(flows) > capacity[j][0]:
                    capacity[j] = (len(flows), r, v)
        if not capacity:
            self.idle = self.patience
            return
        touching = collections.defaultdict(set)
        for j, (_, r, _) in capacity.items():
            for q, _ in ends[j]:
                if q in sign:
                    touching[q].add(r)
        # Nodes: rows with the same capacity rows, then the rows at the tail
        # (head) of one arc.
        parent = {r: r for r in sign}

        def find(r):
            while parent[r] != r:
                parent[r] = parent[parent[r]]
                r = parent[r]
            return r

        first = {}
        for r in sign:
            if touching[r]:
                key = frozenset(touching[r])
                parent[find(r)] = find(first.setdefault(key, r))
        at = {}
        for j, (_, r, _) in capacity.items():
            for q, s in ends[j]:
                if q in sign:
                    side = (r, sign[q] * s > 0)
                    other = at.setdefault(side, q)
                    if commodity[other] != commodity[q]:
                        parent[find(q)] = find(other)
        ids = {}
        self.node = {r: ids.setdefault(find(r), len(ids)) for r in sign}
        self.n = len(ids)
        self.flow_rows = [collections.defaultdict(list) for _ in components]
        for r in sign:
            self.flow_rows[commodity[r]][self.node[r]].append(r)
        self.sign, self.commodity, self.flow = sign, commodity, flow
        self.ends, self.capacity = ends, capacity
        arcs = collections.defaultdict(set)
        for j, (_, r, _) in capacity.items():
            arcs[r].update(self.node[q] for q, _ in ends[j] if q in sign)
        self.arcs = [(r, sorted(nodes)) for r, nodes in sorted(arcs.items())]
        self.neighbours = [set() for _ in range(self.n)]
        for _, nodes in self.arcs:
            for v in nodes:
                self.neighbours[v].update(w for w in nodes if w != v)
        if self.n < 2 or not any(self.neighbours):
            self.idle = self.patience

    def node_sets(self, x):
        """Single nodes, arcs' ends, and the parts left when the arcs with the
        most spare capacity are contracted down to 2 to 6 nodes."""
        sets = {frozenset([v]) for v in range(self.n)}
        sets |= {frozenset(nodes) for _, nodes in self.arcs if len(nodes) == 2}
        slack = [self.rows.b[r] - self.rows.row(r)[1] @ x[self.rows.row(r)[0]] for r, _ in self.arcs]
        order = np.argsort(-np.asarray(slack), kind="stable")
        part = list(range(self.n))

        def find(v):
            while part[v] != v:
                part[v] = part[part[v]]
                v = part[v]
            return v

        left = self.n
        for k in order.tolist():
            nodes = self.arcs[k][1]
            for w in nodes[1:]:
                u, w = find(nodes[0]), find(w)
                if u != w:
                    part[u] = w
                    left -= 1
                    if left <= 6:
                        groups = collections.defaultdict(set)
                        for v in range(self.n):
                            groups[find(v)].add(v)
                        sets |= {frozenset(g) for g in groups.values()}
        return [s for s in sets if len(s) < self.n]

    def base(self, nodes, x):
        """The flow rows of ``nodes`` for the commodities that must come in (or
        go out), and the capacity rows of the arcs whose flow they bound."""
        chosen = {}
        for k, by_node in enumerate(self.flow_rows):
            rs = [r for v in nodes if v in by_node for r in by_node[v]]
            if not rs:
                continue
            demand = sum(-self.sign[r] * self.rows.b[r] / self.flow[r] for r in rs)
            # An equation may be summed either way: take the demand positive.
            flip = -1.0 if demand < 0 and all(r < self.rows.n_eq for r in rs) else 1.0
            if flip * demand > 1e-9:
                for r in rs:
                    weight = flip * self.sign[r] / self.flow[r]
                    # A <= row can only be summed with a weight >= 0.
                    if weight > 0 or r < self.rows.n_eq:
                        chosen[r] = weight
        if not chosen:
            return None
        used, value = [r for r in chosen], [chosen[r] for r in chosen]
        base = self.rows.sum(np.array(used), np.array(value))
        if base is None:
            return None
        # A capacity row enters where C(y) is below the flow it replaces.
        inflow = collections.defaultdict(dict)
        for j, v in zip(base[0].tolist(), base[1].tolist()):
            if v < 0 and j in self.capacity:
                _, r, coefficient = self.capacity[j]
                inflow[r][j] = -v / coefficient
        for r, flows in inflow.items():
            idx, a = self.rows.row(r)
            weight = max(flows.values())
            ints = self.rows.is_int[idx]
            C = weight * (self.rows.b[r] - a[ints] @ x[idx[ints]])
            replaced = sum(w * self.capacity[j][2] * x[j] for j, w in flows.items())
            if C < replaced + 1e-9:
                used.append(r)
                value.append(weight)
        return self.rows.sum(np.array(used), np.array(value))

    def separate(self, x):
        cuts = []
        sets = sorted(self.node_sets(x), key=lambda s: (len(s), sorted(s)))
        tried = set(sets)

        def attempt(nodes):
            base = self.base(nodes, x)
            found = [] if base is None else self.round_base(*base, x, covers=False)
            cuts.extend(found)
            return max((_efficacy(*c, x) for c in found), default=0.0)

        graded = [(attempt(s), s) for s in sets[: self.max_sets]]
        # Grow the best sets by their best neighbour.
        graded.sort(key=lambda item: -item[0])
        budget = self.max_sets
        for grade, nodes in graded[:20]:
            while budget > 0 and len(nodes) < min(self.n - 1, 12):
                around = set().union(*(self.neighbours[v] for v in nodes)) - nodes
                grown = [nodes | {v} for v in sorted(around)[:8]]
                grown = [s for s in grown if s not in tried]
                if not grown:
                    break
                tried.update(grown)
                budget -= len(grown)
                best, nodes = max(((attempt(s), s) for s in grown), key=lambda i: i[0])
                if best <= 0:
                    break
        return cuts


def separators(mip, lower, upper, is_int, variable_bounds=None,
               cancel_aggregation=True, dicut=True, network_cuts=True):
    """The separators whose structure the MIP has."""
    wanted = [
        (CancelAggregation, cancel_aggregation),
        (Dicut, dicut),
        (NetworkCutSets, network_cuts),
    ]
    if not any(on for _, on in wanted) or mip.A.nnz > _MAX_NNZ:
        return []
    rows = _Rows(mip, lower, upper, is_int)
    if not rows.cont.any():
        return []
    built = [cls(rows, variable_bounds) for cls, on in wanted if on]
    return [s for s in built if getattr(s, "applies", s.idle < s.patience)]


# ------------------------------------------------------- rows before the root
_LOOP_ROUNDS = 60
_LOOP_MAX_NEW = 1000  # rows a round
_LOOP_GROW = 10  # ``Dicut.grow``
_LOOP_SLACK_ROUNDS = 3  # a row slack for this many rounds leaves
_LOOP_MIN_SWITCHED = 0.1  # share of a network's arcs opened by a binary
_LOOP_STALL = 5  # stop when this many rounds gain under 0.1% of the total


def dicut_rows(mip, lower, upper, is_int, lp, seconds):
    """Dicut rows that raise the LP bound of ``mip`` over the box, found by
    rounds on ``lp`` (a cut LP of ``jaddle_mip``: ``solve``, ``droppable``,
    ``change``; called for only if the MIP has such a network). Returns
    ``(A, b, stats)``, the rows (``A x <= b``) binding at the last LP, or
    ``None`` without a network or without a gain."""
    ends = time.perf_counter() + seconds
    found = separators(mip, lower, upper, is_int, None, False, True, False)
    if not found:
        return None
    separator = found[0]
    # dano3_3's networks have one or two switched arcs of 529 each: nothing
    # to gain, and its LP takes 8 s.
    separator.networks = [
        net for net in separator.networks if np.mean(net[-2] >= 0) >= _LOOP_MIN_SWITCHED
    ]
    if not separator.networks:
        return None
    separator.grow = _LOOP_GROW
    lp = lp()

    def left():
        return ends - time.perf_counter()

    solved = lp.solve(max(left(), 1e-3))
    if solved is None:
        return None
    values, cuts, best = [solved[3]], [], None
    for _ in range(_LOOP_ROUNDS):
        if left() <= 0:
            break
        x = solved[0]
        separator.seconds = left()
        new = []
        for idx, coef, rhs in separator.separate(x):
            violation = (coef @ x[idx] - rhs) / -rhs  # rhs = -D < 0
            if violation > _MIN_VIOLATION:
                new.append((violation, idx, coef / -rhs))
        if not new:
            break
        new.sort(key=lambda cut: -cut[0])
        new = [
            dict(family="dicut", idx=idx, coef=coef, rhs=-1.0, slack=0)
            for _, idx, coef in new[:_LOOP_MAX_NEW]
        ]
        keep = [
            k
            for k, cut in enumerate(cuts)
            if cut["slack"] < _LOOP_SLACK_ROUNDS or not lp.droppable(k)
        ]
        cuts = [cuts[k] for k in keep] + new
        lp.change(keep, new, cuts)
        solved = lp.solve(max(left(), 1e-3))
        if solved is None:
            break  # out of time: the last solved round's rows stand
        x = solved[0]
        for cut in cuts:
            tight = -1.0 - cut["coef"] @ x[cut["idx"]] <= 1e-7
            cut["slack"] = 0 if tight else cut["slack"] + 1
        values.append(solved[3])
        best = [cut for cut in cuts if cut["slack"] == 0]
        if len(values) > _LOOP_STALL and (
            values[-1] - values[-1 - _LOOP_STALL] < 1e-3 * (values[-1] - values[0])
        ):
            break
    gain = values[-1] - values[0]
    if not best or gain < 1e-4 * max(1.0, abs(values[-1])):
        return None
    A = sp.csr_matrix(
        (
            np.concatenate([cut["coef"] for cut in best]),
            np.concatenate([cut["idx"] for cut in best]),
            np.cumsum([0] + [cut["idx"].size for cut in best]),
        ),
        shape=(len(best), mip.A.shape[1]),
    )
    stats = {
        "rows": len(best),
        "rounds": len(values) - 1,
        "bound_before": values[0],
        "bound": values[-1],
        "seconds": seconds - left(),
    }
    return A, -np.ones(len(best)), stats
