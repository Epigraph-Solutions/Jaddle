"""
Feasibility Jump on a CUDA GPU, a population of chains at once (optional:
``pip install jaddle[gpu_jump]``). ``jaddle_mip.solve(gpu_jump=True)`` runs it
as a background lane (``_GpuJumpLane``).

Each chain is one thread block running the incremental jump of
``_jump_numba`` (the same jump values, scores, sampling of 25 improving
variables, and weighting of the violated rows at a local minimum), with the
block's threads parallel over the rows a move touches. The chains share the
rows (read only); each has its own point, row weights and objective cutoff.
A chain that reaches a point meeting every row keeps it (``best``), lowers its
own cutoff below it and moves on, as ``_jump_numba.run``'s ``improve_row``.

A chain is slower than the host's jump (on academictimetablesmall about
10,000 moves a second against 300,000), so the population pays where one
trajectory stalls or a move is heavy: on satellites2-40 128 chains found a
point in 3.4 s where the host's jump found none; on bab3, whose duty columns
sit in eight rows of 101,656 entries, the chains made 7,700 moves a second
against the host's 290.
"""

import math

import numpy as np

if not hasattr(np, "row_stack"):
    # numba-cuda 0.30.4 registers an overload for ``np.row_stack``, which
    # NumPy 2.5 removed; its import fails without the alias.
    np.row_stack = np.vstack

from numba import config as _numba_config  # noqa: E402
from numba import cuda, float64, int64  # noqa: E402
from numba.cuda.random import (  # noqa: E402
    create_xoroshiro128p_states,
    xoroshiro128p_uniform_float64 as urand,
)

# A population smaller than the device's multiprocessors is deliberate (the
# chains share the device with the search's LPs): no low-occupancy warning.
_numba_config.CUDA_LOW_OCCUPANCY_WARNINGS = 0

B = 128  # threads per chain (block)
SAMPLE = 25  # improving variables sampled per step, as ``_jump_numba``
EPS = 1e-12
MEDBUF = 96  # weighted-median buffer (interval ends); longer columns try neighbours
INF = math.inf


# ------------------------------------------------------------------ device helpers
@cuda.jit(device=True, inline=True)
def _viol(a, lo, hi):
    return max(a - hi, 0.0) + max(lo - a, 0.0)


@cuda.jit(device=True, inline=True)
def _hi(i, obj, cut, ru):
    return cut if i == obj else ru[i]


@cuda.jit(device=True)
def _change(p, j, value, X, ACT, W, col_ptr, col_row, col_val, rl, ru, obj, cut):
    d = value - X[p, j]
    tot = 0.0
    for q in range(col_ptr[j], col_ptr[j + 1]):
        i = col_row[q]
        a = ACT[p, i]
        hi = _hi(i, obj, cut, ru)
        tot += W[p, i] * (_viol(a + col_val[q] * d, rl[i], hi) - _viol(a, rl[i], hi))
    return tot


@cuda.jit(device=True)
def _jump(p, j, X, ACT, W, col_ptr, col_row, col_val, rl, ru, obj, cut, lo, up, isint):
    """(target, change) of variable j: weighted median of its rows' interval ends, integers rounded
    both ways, the best neighbour when that is the current value (as _jump_numba._jump)."""
    start = col_ptr[j]
    k = col_ptr[j + 1] - start
    xj = X[p, j]
    best = xj
    if 0 < 2 * k <= MEDBUF:
        bv = cuda.local.array(MEDBUF, float64)
        bw = cuda.local.array(MEDBUF, float64)
        half = 0.0
        for q in range(k):
            i = col_row[start + q]
            a = col_val[start + q]
            rest = ACT[p, i] - a * xj
            tl = (rl[i] - rest) / a
            tu = (_hi(i, obj, cut, ru) - rest) / a
            if a > 0:
                bv[2 * q] = tl
                bv[2 * q + 1] = tu
            else:
                bv[2 * q] = tu
                bv[2 * q + 1] = tl
            wt = W[p, i] * abs(a)
            bw[2 * q] = wt
            bw[2 * q + 1] = wt
            half += wt
        size = 2 * k
        for q in range(1, size):
            v = bv[q]
            wv = bw[q]
            r = q - 1
            while r >= 0 and bv[r] > v:
                bv[r + 1] = bv[r]
                bw[r + 1] = bw[r]
                r -= 1
            bv[r + 1] = v
            bw[r + 1] = wv
        running = 0.0
        thr = half * (1.0 - 1e-12)
        for q in range(size):
            running += bw[q]
            if running >= thr:
                best = bv[q]
                break
    lo_j = lo[j]
    up_j = up[j]
    best = min(max(best, lo_j), up_j)
    if not math.isfinite(best):
        best = xj
    if isint[j]:
        down = min(max(math.floor(best), lo_j), up_j)
        upv = min(max(math.ceil(best), lo_j), up_j)
    else:
        down = best
        upv = best
    cd = _change(p, j, down, X, ACT, W, col_ptr, col_row, col_val, rl, ru, obj, cut)
    cu = cd if upv == down else _change(p, j, upv, X, ACT, W, col_ptr, col_row, col_val, rl, ru, obj, cut)
    if cu < cd:
        target = upv
        change = cu
    else:
        target = down
        change = cd
    if (isint[j] or 2 * k > MEDBUF) and abs(target - xj) <= EPS:
        below = min(max(xj - 1.0, lo_j), up_j)
        above = min(max(xj + 1.0, lo_j), up_j)
        cb = _change(p, j, below, X, ACT, W, col_ptr, col_row, col_val, rl, ru, obj, cut) if below < xj else INF
        ca = _change(p, j, above, X, ACT, W, col_ptr, col_row, col_val, rl, ru, obj, cut) if above > xj else INF
        if ca < cb:
            target = above
            change = ca
        else:
            target = below
            change = cb
    return target, change


@cuda.jit(device=True)
def _good_add(p, k, s, INLIST, NGOOD, GOOD):
    """Put k in the chain's good list when its score is positive (stale entries stay until compaction)."""
    if s > EPS:
        if cuda.atomic.exch(INLIST, (p, k), 1) == 0:
            pos = cuda.atomic.add(NGOOD, p, 1)
            GOOD[p, pos] = k


@cuda.jit(device=True)
def _refresh(p, k, X, ACT, W, TARGET, SCORE, INLIST, NGOOD, GOOD,
             col_ptr, col_row, col_val, rl, ru, obj, cut, lo, up, isint):
    t, ch = _jump(p, k, X, ACT, W, col_ptr, col_row, col_val, rl, ru, obj, cut, lo, up, isint)
    TARGET[p, k] = t
    s = -ch if abs(t - X[p, k]) > EPS else -INF
    SCORE[p, k] = s
    _good_add(p, k, s, INLIST, NGOOD, GOOD)


@cuda.jit(device=True, inline=True)
def _term(p, k, a, act_i, i, X, TARGET, rl, ru, obj, cut):
    """Row i's term in score[k] per unit weight at activity act_i (two-valued k)."""
    hi = _hi(i, obj, cut, ru)
    return _viol(act_i, rl[i], hi) - _viol(act_i + a * (TARGET[p, k] - X[p, k]), rl[i], hi)


@cuda.jit(device=True)
def _argmax_block(val, key, red_v, red_k):
    """Block-wide argmax of (val, key) per thread; returns the winner's key to every thread."""
    t = cuda.threadIdx.x
    red_v[t] = val
    red_k[t] = key
    cuda.syncthreads()
    s = B // 2
    while s > 0:
        if t < s:
            if red_v[t + s] > red_v[t] or (red_k[t] < 0 and red_k[t + s] >= 0):
                red_v[t] = red_v[t + s]
                red_k[t] = red_k[t + s]
        cuda.syncthreads()
        s //= 2
    k = red_k[0]
    cuda.syncthreads()
    return k


@cuda.jit(device=True)
def _set_cut(p, old, cut, X, ACT, W, SCORE, TARGET, GOOD, INLIST, NGOOD, VIOL, VPOS, NVIOL,
             STAMP, EPOCH, DIRTY, LASTCUT, shi, row_ptr, row_col, row_val, col_ptr, col_row, col_val,
             rl, ru, tol, lo, up, isint, flip, obj):
    """The objective row's bound moves from ``old`` to ``cut`` (every thread of the block calls this):
    its two-valued variables' terms are updated, the rest refreshed, the violated set fixed."""
    t = cuda.threadIdx.x
    i = obj
    ai = ACT[p, i]
    if t == 0:
        EPOCH[p] += 1
        shi[1] = 0
    cuda.syncthreads()
    ep = EPOCH[p]
    for e in range(row_ptr[i] + t, row_ptr[i + 1], B):
        k = row_col[e]
        if flip[k]:
            a = row_val[e]
            d = TARGET[p, k] - X[p, k]
            tnew = _viol(ai, rl[i], cut) - _viol(ai + a * d, rl[i], cut)
            told = _viol(ai, rl[i], old) - _viol(ai + a * d, rl[i], old)
            s = SCORE[p, k] + W[p, i] * (tnew - told)
            SCORE[p, k] = s
            _good_add(p, k, s, INLIST, NGOOD, GOOD)
        elif STAMP[p, k] != ep:
            STAMP[p, k] = ep
            DIRTY[p, cuda.atomic.add(shi, 1, 1)] = k
    cuda.syncthreads()
    if t == 0:
        LASTCUT[p] = cut
    for d in range(t, shi[1], B):
        _refresh(p, DIRTY[p, d], X, ACT, W, TARGET, SCORE, INLIST, NGOOD, GOOD,
                 col_ptr, col_row, col_val, rl, ru, obj, cut, lo, up, isint)
    if t == 0:
        bad = _viol(ai, rl[i], cut) > tol[i]
        if bad and VPOS[p, i] < 0:
            pos = NVIOL[p]
            VIOL[p, pos] = i
            VPOS[p, i] = pos
            NVIOL[p] = pos + 1
        elif not bad and VPOS[p, i] >= 0:
            last = VIOL[p, NVIOL[p] - 1]
            VIOL[p, VPOS[p, i]] = last
            VPOS[p, last] = VPOS[p, i]
            VPOS[p, i] = -1
            NVIOL[p] -= 1
    cuda.syncthreads()


# ------------------------------------------------------------------ kernel
# Cached on disk: compiling takes several seconds, mostly holding the GIL, so
# without the cache every solve's root waited for it.
@cuda.jit(cache=True)
def fj_kernel(X, ACT, W, SCORE, TARGET, GOOD, GOOD2, INLIST, NGOOD, VIOL, VPOS, NVIOL,
              STAMP, EPOCH, DIRTY, CUT, LASTCUT, STATUS, MOVES, BEST, BESTOBJ,
              row_ptr, row_col, row_val, col_ptr, col_row, col_val,
              rl, ru, tol, lo, up, isint, flip, obj, step, step_rel, iters, init, rng):
    p = cuda.blockIdx.x
    t = cuda.threadIdx.x
    gid = p * B + t
    m = rl.shape[0]
    n = lo.shape[0]
    shi = cuda.shared.array(4, int64)  # 0: chosen j, 1: n dirty, 2: row, 3: counter
    shf = cuda.shared.array(2, float64)
    red_v = cuda.shared.array(B, float64)
    red_k = cuda.shared.array(B, int64)
    cut = CUT[p]

    if init:
        for i in range(t, m, B):
            s = 0.0
            for q in range(row_ptr[i], row_ptr[i + 1]):
                s += row_val[q] * X[p, row_col[q]]
            ACT[p, i] = s
            VPOS[p, i] = -1
        if t == 0:
            NVIOL[p] = 0
            NGOOD[p] = 0
            EPOCH[p] = 1
            MOVES[p] = 0
        cuda.syncthreads()
        for i in range(t, m, B):
            if _viol(ACT[p, i], rl[i], _hi(i, obj, cut, ru)) > tol[i]:
                pos = cuda.atomic.add(NVIOL, p, 1)
                VIOL[p, pos] = i
                VPOS[p, i] = pos
        for j in range(t, n, B):
            INLIST[p, j] = 0
            STAMP[p, j] = 0
        cuda.syncthreads()
        for j in range(t, n, B):
            _refresh(p, j, X, ACT, W, TARGET, SCORE, INLIST, NGOOD, GOOD,
                     col_ptr, col_row, col_val, rl, ru, obj, cut, lo, up, isint)
        if t == 0:
            LASTCUT[p] = cut
        cuda.syncthreads()
    elif LASTCUT[p] != cut:
        _set_cut(p, LASTCUT[p], cut, X, ACT, W, SCORE, TARGET, GOOD, INLIST, NGOOD, VIOL, VPOS, NVIOL,
                 STAMP, EPOCH, DIRTY, LASTCUT, shi, row_ptr, row_col, row_val, col_ptr, col_row, col_val,
                 rl, ru, tol, lo, up, isint, flip, obj)

    for _ in range(iters):
        if NVIOL[p] == 0:
            # A point: keep it, ask for a better one (as the numba jump's improve mode) and go on.
            for e in range(t, n, B):
                BEST[p, e] = X[p, e]
            if t == 0:
                STATUS[p] = 1
                BESTOBJ[p] = ACT[p, obj]
            cuda.syncthreads()
            newcut = ACT[p, obj] - max(step, step_rel * abs(ACT[p, obj]))
            if not newcut < cut:
                return
            _set_cut(p, cut, newcut, X, ACT, W, SCORE, TARGET, GOOD, INLIST, NGOOD, VIOL, VPOS, NVIOL,
                     STAMP, EPOCH, DIRTY, LASTCUT, shi, row_ptr, row_col, row_val, col_ptr, col_row, col_val,
                     rl, ru, tol, lo, up, isint, flip, obj)
            cut = newcut
            if t == 0:
                CUT[p] = newcut
            if NVIOL[p] == 0:
                return  # within the row's tolerance
            continue
        # ---- pick j among the good variables
        j = -1
        for attempt in range(2):
            ng = NGOOD[p]
            val = -INF
            key = -1
            if ng > 0 and t < SAMPLE:
                if ng <= SAMPLE:
                    idx = t if t < ng else -1
                else:
                    idx = min(int(urand(rng, gid) * ng), ng - 1)
                if idx >= 0:
                    k = GOOD[p, idx]
                    s = SCORE[p, k]
                    if s > EPS:
                        val = s
                        key = k
            j = _argmax_block(val, key, red_v, red_k)
            if j >= 0 or ng == 0:
                break
            # every sampled entry stale: compact the list
            if t == 0:
                shi[3] = 0
            cuda.syncthreads()
            for e in range(t, ng, B):
                k = GOOD[p, e]
                if SCORE[p, k] > EPS:
                    GOOD2[p, cuda.atomic.add(shi, 3, 1)] = k
                else:
                    INLIST[p, k] = 0
            cuda.syncthreads()
            cnt = shi[3]
            for e in range(t, cnt, B):
                GOOD[p, e] = GOOD2[p, e]
            if t == 0:
                NGOOD[p] = cnt
            cuda.syncthreads()
        if j < 0:
            # ---- local minimum: violated rows heavier by 1, then the best variable of a random one moves
            if t == 0:
                EPOCH[p] += 1
                shi[1] = 0
            cuda.syncthreads()
            ep = EPOCH[p]
            nv = NVIOL[p]
            for q in range(nv):
                i = VIOL[p, q]
                ai = ACT[p, i]
                for e in range(row_ptr[i] + t, row_ptr[i + 1], B):
                    k = row_col[e]
                    if flip[k]:
                        dv = _term(p, k, row_val[e], ai, i, X, TARGET, rl, ru, obj, cut)
                        s = cuda.atomic.add(SCORE, (p, k), dv) + dv
                        _good_add(p, k, s, INLIST, NGOOD, GOOD)
                    elif cuda.atomic.exch(STAMP, (p, k), ep) != ep:
                        DIRTY[p, cuda.atomic.add(shi, 1, 1)] = k
            cuda.syncthreads()
            for q in range(t, nv, B):
                W[p, VIOL[p, q]] += 1.0
            cuda.syncthreads()
            for d in range(t, shi[1], B):
                _refresh(p, DIRTY[p, d], X, ACT, W, TARGET, SCORE, INLIST, NGOOD, GOOD,
                         col_ptr, col_row, col_val, rl, ru, obj, cut, lo, up, isint)
            if t == 0:
                shi[2] = VIOL[p, min(int(urand(rng, gid) * nv), nv - 1)]
                shf[0] = urand(rng, gid)
            cuda.syncthreads()
            r = shi[2]
            pick_random = shf[0] < 0.01
            val = -INF
            key = -1
            for e in range(row_ptr[r] + t, row_ptr[r + 1], B):
                k = row_col[e]
                if abs(TARGET[p, k] - X[p, k]) > EPS:
                    v = urand(rng, gid) if pick_random else SCORE[p, k]
                    if v > val or key < 0:
                        val = v
                        key = k
            j = _argmax_block(val, key, red_v, red_k)
            if j < 0:
                continue
        # ---- move j
        if t == 0:
            d = TARGET[p, j] - X[p, j]
            shf[1] = d
            X[p, j] = TARGET[p, j]
            EPOCH[p] += 1
            STAMP[p, j] = EPOCH[p]
            shi[1] = 0
            MOVES[p] += 1
        cuda.syncthreads()
        d = shf[1]
        ep = EPOCH[p]
        for c in range(col_ptr[j], col_ptr[j + 1]):
            i = col_row[c]
            old = ACT[p, i]
            new = old + col_val[c] * d
            wi = W[p, i]
            for e in range(row_ptr[i] + t, row_ptr[i + 1], B):
                k = row_col[e]
                if k == j:
                    continue
                if flip[k]:
                    a = row_val[e]
                    s = SCORE[p, k] + wi * (_term(p, k, a, new, i, X, TARGET, rl, ru, obj, cut)
                                            - _term(p, k, a, old, i, X, TARGET, rl, ru, obj, cut))
                    SCORE[p, k] = s
                    _good_add(p, k, s, INLIST, NGOOD, GOOD)
                elif STAMP[p, k] != ep:
                    STAMP[p, k] = ep
                    DIRTY[p, cuda.atomic.add(shi, 1, 1)] = k
            cuda.syncthreads()
            if t == 0:
                ACT[p, i] = new
                bad = _viol(new, rl[i], _hi(i, obj, cut, ru)) > tol[i]
                if bad and VPOS[p, i] < 0:
                    pos = NVIOL[p]
                    VIOL[p, pos] = i
                    VPOS[p, i] = pos
                    NVIOL[p] = pos + 1
                elif not bad and VPOS[p, i] >= 0:
                    last = VIOL[p, NVIOL[p] - 1]
                    VIOL[p, VPOS[p, i]] = last
                    VPOS[p, last] = VPOS[p, i]
                    VPOS[p, i] = -1
                    NVIOL[p] -= 1
            cuda.syncthreads()
        if t == 0:
            _refresh(p, j, X, ACT, W, TARGET, SCORE, INLIST, NGOOD, GOOD,
                     col_ptr, col_row, col_val, rl, ru, obj, cut, lo, up, isint)
        for q in range(t, shi[1], B):
            _refresh(p, DIRTY[p, q], X, ACT, W, TARGET, SCORE, INLIST, NGOOD, GOOD,
                     col_ptr, col_row, col_val, rl, ru, obj, cut, lo, up, isint)
        cuda.syncthreads()


# ------------------------------------------------------------------ host side
def available():
    """Whether a CUDA device can run the kernel."""
    try:
        return cuda.is_available()
    except Exception:
        return False


def bytes_per_chain(n, m):
    """Device memory one chain takes: its point, best point, jump targets and
    scores (8 bytes each per column), good lists, stamps and dirty list (24),
    and its activities, weights and violated set (24 per row)."""
    return 56 * n + 24 * m


class Population:
    """``chains`` jump chains on the device over the scaled rows of
    ``jaddle_mip._jump_rows`` (CSR ``A``, bounds ``row_lower``/``row_upper``,
    tolerances ``row_tol``), whose last row ``obj`` is the objective; its
    upper bound is each chain's cutoff (scaled), lowered by ``step`` past
    each point a chain finds. Chains start from ``x0`` (all the same: their
    random streams differ). Past a point of scaled objective ``v`` a chain
    asks for one below ``v - max(step, step_rel * |v|)``."""

    def __init__(self, A, row_lower, row_upper, row_tol, lower, upper, is_int,
                 step, step_rel, x0, chains, seed=0):
        A = A.tocsr()
        C = A.tocsc()
        m, n = A.shape
        self.n, self.m, self.chains = n, m, int(chains)
        self.obj = m - 1
        self.step = float(step)
        self.step_rel = float(step_rel)
        lower = np.asarray(lower, np.float64)
        upper = np.asarray(upper, np.float64)
        is_int = np.asarray(is_int, bool)
        flip = is_int & (upper - lower == 1.0)
        put = cuda.to_device
        self.rows = (
            put(A.indptr.astype(np.int32)), put(A.indices.astype(np.int32)),
            put(A.data.astype(np.float64)), put(C.indptr.astype(np.int32)),
            put(C.indices.astype(np.int32)), put(C.data.astype(np.float64)),
        )
        ru = np.array(row_upper, np.float64)
        ru[self.obj] = np.inf  # the cutoff is per chain
        self.box = (
            put(np.asarray(row_lower, np.float64)), put(ru), put(np.asarray(row_tol, np.float64)),
            put(lower), put(upper), put(is_int.astype(np.uint8)), put(flip.astype(np.uint8)),
        )
        P = self.chains
        x0 = np.clip(np.asarray(x0, np.float64), lower, upper)
        self.X = put(np.repeat(x0[None], P, 0))
        self.ACT = cuda.device_array((P, m), np.float64)
        self.W = put(np.ones((P, m)))
        self.SCORE = cuda.device_array((P, n), np.float64)
        self.TARGET = cuda.device_array((P, n), np.float64)
        self.GOOD = cuda.device_array((P, n), np.int32)
        self.GOOD2 = cuda.device_array((P, n), np.int32)
        self.INLIST = cuda.device_array((P, n), np.int32)
        self.NGOOD = put(np.zeros(P, np.int64))
        self.VIOL = cuda.device_array((P, m), np.int32)
        self.VPOS = cuda.device_array((P, m), np.int32)
        self.NVIOL = put(np.zeros(P, np.int64))
        self.STAMP = cuda.device_array((P, n), np.int64)
        self.EPOCH = put(np.zeros(P, np.int64))
        self.DIRTY = cuda.device_array((P, n), np.int32)
        self.CUT = put(np.full(P, np.inf))
        self.LASTCUT = put(np.full(P, np.inf))
        self.STATUS = put(np.zeros(P, np.int32))
        self.MOVES = put(np.zeros(P, np.int64))
        self.BEST = cuda.device_array((P, n), np.float64)
        self.BESTOBJ = put(np.full(P, np.inf))
        self.rng = create_xoroshiro128p_states(P * B, seed=seed)
        self.stream = cuda.stream()
        self.initialised = False

    def launch(self, moves):
        """Up to ``moves`` moves on every chain, without waiting: ``done``
        says when they are over."""
        fj_kernel[self.chains, B, self.stream](
            self.X, self.ACT, self.W, self.SCORE, self.TARGET, self.GOOD, self.GOOD2,
            self.INLIST, self.NGOOD, self.VIOL, self.VPOS, self.NVIOL, self.STAMP,
            self.EPOCH, self.DIRTY, self.CUT, self.LASTCUT, self.STATUS, self.MOVES,
            self.BEST, self.BESTOBJ, *self.rows, *self.box, self.obj, self.step, self.step_rel,
            int(moves), 0 if self.initialised else 1, self.rng,
        )
        self.initialised = True
        self.event = cuda.event()
        self.event.record(self.stream)

    def done(self):
        return self.event.query()

    def harvest(self, limit=4):
        """The best points found since the last harvest, best first, as
        ``(scaled objective, x)``, at most ``limit`` of them."""
        status = self.STATUS.copy_to_host(stream=self.stream)
        self.stream.synchronize()
        found = np.flatnonzero(status == 1)
        if found.size == 0:
            return []
        objective = self.BESTOBJ.copy_to_host(stream=self.stream)
        self.stream.synchronize()
        order = found[np.argsort(objective[found])][:limit]
        points = [(float(objective[p]), self.BEST[p].copy_to_host()) for p in order]
        self.STATUS.copy_to_device(np.zeros(self.chains, np.int32), stream=self.stream)
        self.stream.synchronize()
        return points

    def lower_cutoff(self, value):
        """Every chain looks for points better than scaled objective
        ``value``; a chain whose own cutoff is lower keeps it."""
        cut = value - max(self.step, self.step_rel * abs(value))
        current = self.CUT.copy_to_host(stream=self.stream)
        self.stream.synchronize()
        self.CUT.copy_to_device(np.minimum(current, cut), stream=self.stream)
        self.stream.synchronize()

    def moves(self):
        moves = self.MOVES.copy_to_host(stream=self.stream)
        self.stream.synchronize()
        return int(moves.sum())
