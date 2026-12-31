"""Symmetry breaking from a stabilizer chain (Schreier-Sims table cuts,
Liberti and Ostrowski 2014; SCIP's "SST cuts"), after popso's use of them
(https://github.com/gozwei/popso, Apache-2.0); written anew here.

Given a group G of column symmetries of a MIP, pick a leader l with orbit O
under G: some optimal solution has ``x_l = max over O`` (map the maximiser
onto l), so ``x_f <= x_l`` for f in O keeps an optimum. The stabilizer of l
preserves those rows, so the step repeats with it. A binary follower that no
row allows to be 1 together with its binary leader is fixed to 0, and so is
every orbit holding a column fixed this way.
"""

import numpy as np
import scipy.sparse as sp

_MAX_LEADERS = 1000
# Entries of permutations composed, at most: bounds the time.
_MAX_WORK = 200_000_000
_MAX_GENERATORS = 64
_SCHREIER = 16


def _orbits(generators, n):
    """A label per column: its orbit under the permutations."""
    if not generators:
        return np.arange(n)
    rows = np.concatenate([np.flatnonzero(g != np.arange(n)) for g in generators])
    cols = np.concatenate([g[g != np.arange(n)] for g in generators])
    graph = sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n))
    return sp.csgraph.connected_components(graph, directed=False)[1]


def _stabilizer(generators, leader, rng):
    """Generators of a subgroup of the stabilizer of ``leader``: those that
    fix it, plus random Schreier generators ``u_z^-1 s u_x``. A weak subgroup
    only means fewer reductions, never invalid ones. Returns ``(generators,
    work)``."""
    n = generators[0].size
    kept = [g for g in generators if g[leader] == leader][:_MAX_GENERATORS]
    moving = [g for g in generators if g[leader] != leader][:32]
    if not moving:
        return kept, 0
    # u[x] maps the leader to x (a breadth-first tree of its orbit).
    u = {leader: np.arange(n)}
    queue, work = [leader], 0
    for x in queue:
        for s in moving:
            z = int(s[x])
            if z not in u:
                u[z] = s[u[x]]
                queue.append(z)
                work += n
        if work > _MAX_WORK // 8:
            break
    seen = {g.tobytes() for g in kept}
    added = 0
    for _ in range(3 * _SCHREIER):
        if added >= _SCHREIER:
            break
        x = queue[rng.integers(len(queue))]
        s = moving[rng.integers(len(moving))]
        z = int(s[x])
        if z not in u:
            continue
        inverse = np.empty(n, np.int64)
        inverse[u[z]] = np.arange(n)
        g = inverse[s[u[x]]]
        work += 3 * n
        if (g != np.arange(n)).any() and g.tobytes() not in seen:
            seen.add(g.tobytes())
            kept.append(g)
            added += 1
    return kept, work


def sst_reductions(mip, generators, lower, upper, max_rows=None, seed=0):
    """``generators`` are full column permutations (or ``(moved, image)``
    pairs) that keep ``mip`` over ``[lower, upper]``. Returns ``(followers,
    upper, leaders)``: ``followers`` the ``(leader, follower)`` pairs of the
    rows ``x_follower <= x_leader``, ``upper`` with the fixings."""
    n = mip.num_variables
    perms = []
    for g in generators:
        if isinstance(g, tuple):
            perm = np.arange(n)
            perm[g[0]] = g[1]
            g = perm
        perms.append(np.asarray(g, np.int64))
    upper = np.array(upper, np.float64)
    lower = np.asarray(lower, np.float64)
    is_int = np.asarray(mip.integrality, bool)
    binary = is_int & (lower == 0) & (upper == 1)
    max_rows = 2 * n + 1000 if max_rows is None else max_rows

    A = sp.csr_matrix(mip.A, dtype=np.float64)
    columns = A.tocsc()
    b = np.asarray(mip.b, np.float64)
    equation = np.arange(A.shape[0]) < mip.n_eq
    low, high = A.multiply(A > 0).tocsr(), A.multiply(A < 0).tocsr()
    finite_up = np.where(np.isfinite(upper), upper, 0.0)
    finite_low = np.where(np.isfinite(lower), lower, 0.0)
    least = low @ finite_low + high @ finite_up
    most = low @ finite_up + high @ finite_low
    unbounded = abs(A) @ (~np.isfinite(lower) | ~np.isfinite(upper)).astype(float) > 0
    tolerance = 1e-6 * (1 + np.abs(b))

    def conflicts(leader, members):
        """The binaries of ``members`` no row allows to be 1 with ``leader``."""
        member = np.zeros(n, bool)
        member[members] = binary[members]
        member[leader] = False
        found = np.zeros(n, bool)
        if not binary[leader]:
            return found
        for k in range(columns.indptr[leader], columns.indptr[leader + 1]):
            r, al = columns.indices[k], columns.data[k]
            if unbounded[r]:
                continue
            s, e = A.indptr[r], A.indptr[r + 1]
            f, af = A.indices[s:e], A.data[s:e]
            f, af = f[member[f]], af[member[f]]
            bad = least[r] + max(al, 0) + np.maximum(af, 0) > b[r] + tolerance[r]
            if equation[r]:
                bad |= most[r] + min(al, 0) + np.minimum(af, 0) < b[r] - tolerance[r]
            found[f[bad]] = True
        return found

    rng = np.random.default_rng(seed)
    group, pairs, zero = perms, [], np.zeros(n, bool)
    leaders, work, scores = 0, 0, {}
    while group and leaders < _MAX_LEADERS and len(pairs) <= max_rows and work <= _MAX_WORK:
        labels = _orbits(group, n)
        order = np.argsort(labels, kind="stable")
        starts = np.flatnonzero(np.r_[True, np.diff(labels[order]) != 0, True])
        best, best_key = None, None
        for s, e in zip(starts[:-1], starts[1:]):
            members = order[s:e]
            r = int(members[0])
            if members.size < 2 or not is_int[r]:
                continue
            if zero[members].any():
                zero[members[binary[members]]] = True
                continue
            # A stabilizer's orbits refine the ones before: the same first
            # member and size is the same orbit.
            key = scores.get((r, members.size))
            if key is None:
                key = scores[r, members.size] = (int(conflicts(r, members).sum()), members.size)
            if best is None or key > best_key:
                best, best_key = members, key
        if best is None:
            break
        leader = int(best[0])
        conflicting = conflicts(leader, best)
        for f in best[1:].tolist():
            if conflicting[f]:
                zero[f] = True
            else:
                pairs.append((leader, f))
        leaders += 1
        group, spent = _stabilizer(group, leader, rng)
        work += spent + n * len(group)
    upper[zero] = 0.0
    return [(l, f) for l, f in pairs if not zero[f]], upper, leaders
