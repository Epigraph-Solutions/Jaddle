"""
Structure detection for decompositions (``detect``), in the manner of GCG.

A decomposition is a bordered block-diagonal form of the constraint matrix:
a set of linking rows (the border) whose removal splits the columns into
blocks, each with rows of its own. Several detectors each propose borders
or column partitions; every proposal becomes a ``Decomposition``
(``jaddle_lagrange.decomposition_from_partition``) and is scored by GCG's
"max white" score, the share of the matrix area that lies neither in a
block nor in the border:

    score = 1 - (sum_k rows_k * cols_k + border_rows * n) / (m * n)

Detectors (each skipped when it would pass its time share):

* ``connected``: the connected components of the row-column graph, with no
  border (independent blocks).
* ``long_rows``: the rows at least as long as a quantile of the row lengths
  (a sweep of quantiles; ``jaddle_mip.linking_blocks`` fixes one).
* ``row_class``: the rows of one class, or of two classes together, as the
  border. A row's class is its type (precedence, set partitioning /
  covering / packing, knapsack, other; equality or not) and, when the model
  has row names, its name's prefix (the letters before the first digit or
  separator), as GCG's constraint classifiers do.
* ``column_dim``: the columns of a named index family split by the values
  of one index dimension (``jaddle_lns.name_structure``), as GCG's variable
  classifiers do; every dimension of the largest families, not only time.
* ``partition``: a k-way partition of the columns, for a few k: the
  columns in reverse Cuthill-McKee order of the row-column graph (rows
  longer than ``long_row`` left out, they are border anyway) cut into k
  equal pieces, then refined by moving boundary columns to the block that
  makes the most of their rows internal, within a balance limit. It stands
  in for GCG's hypergraph partitioning (hMETIS), with no extra dependency.

Blocks past ``max_blocks`` are merged, largest first into the lightest
(LPT), which keeps the border valid and only drops rows from it. Columns in
no internal row form one block with no rows.
"""

import collections
import re
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph

from .jaddle_lagrange import decomposition_from_partition


class Candidate(
    collections.namedtuple("Candidate", "decomposition detector detail score stats")
):
    """A proposed decomposition: its ``Decomposition``, the ``detector``
    that found it and that detector's ``detail`` (a string), its
    max-white ``score`` and ``stats`` (``blocks``, ``linking_rows``,
    ``border_share``, ``largest_block_share``)."""

    __slots__ = ()

    def __repr__(self):
        s = self.stats
        return (
            f"Candidate({self.detector}[{self.detail}], score {self.score:.4f}, "
            f"{s['blocks']} blocks, {s['linking_rows']} linking rows "
            f"({100 * s['border_share']:.1f}%), largest block "
            f"{100 * s['largest_block_share']:.1f}% of columns)"
        )


ROW_KINDS = ("precedence", "partition", "cover", "packing", "knapsack", "other")


def row_kinds(mip):
    """Each row's type, vectorised: an index into ``ROW_KINDS``."""
    A = sp.csr_matrix(mip.A)
    m = A.shape[0]
    lengths = np.diff(A.indptr)
    row_of = np.repeat(np.arange(m), lengths)
    vals = A.data
    is_int = mip.integrality
    binary = is_int & (mip.lower >= 0) & (mip.upper <= 1)

    def all_rows(mask):
        bad = np.bincount(row_of, weights=~mask, minlength=m)
        return bad == 0

    pos = all_rows(vals > 0)
    neg = all_rows(vals < 0)
    one_sign = (pos | neg) & (lengths > 0)
    first = np.zeros(m)
    first[lengths > 0] = vals[A.indptr[:-1][lengths > 0]]
    same_abs = all_rows(np.isclose(np.abs(vals), np.abs(first[row_of])))
    all_bin = all_rows(binary[A.indices])
    all_int = all_rows(is_int[A.indices])
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = np.where(first != 0, mip.row_lower / np.where(first == 0, 1, first), np.nan)
        hi = np.where(first != 0, mip.row_upper / np.where(first == 0, 1, first), np.nan)
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    kind = np.full(m, ROW_KINDS.index("other"), np.int64)
    setppc = one_sign & same_abs & all_bin
    knap = one_sign & all_int & ~(np.isfinite(mip.row_lower) & np.isfinite(mip.row_upper))
    kind[knap] = ROW_KINDS.index("knapsack")
    kind[setppc & np.isclose(hi, 1) & ~np.isclose(lo, 1)] = ROW_KINDS.index("packing")
    kind[setppc & np.isclose(lo, 1) & ~np.isclose(hi, 1)] = ROW_KINDS.index("cover")
    kind[setppc & np.isclose(lo, 1) & np.isclose(hi, 1)] = ROW_KINDS.index("partition")
    two = lengths == 2
    if two.any():
        start = A.indptr[:-1][two]
        prec = vals[start] * vals[start + 1] < 0
        idx = np.flatnonzero(two)[prec]
        kind[idx] = ROW_KINDS.index("precedence")
    return kind


_PREFIX = re.compile(r"^([A-Za-z]+)")


def row_classes(mip):
    """Each row's class label (an int) and the classes' names: its type
    and whether it is an equality, refined by its name's prefix when the
    model has row names."""
    kind = row_kinds(mip)
    eq = np.arange(mip.A.shape[0]) < mip.n_eq
    keys = [f"{ROW_KINDS[k]}{'=' if e else ''}" for k, e in zip(kind, eq)]
    names = getattr(mip, "row_names", None)
    if names is not None and len(names) == len(keys):
        prefixes = []
        for s in names:
            hit = _PREFIX.match(str(s))
            prefixes.append(hit.group(1) if hit else "")
        # Prefixes only when they say something: few of them, not all one.
        distinct = set(prefixes)
        if 1 < len(distinct) <= 64:
            keys = [f"{p}:{k}" for p, k in zip(prefixes, keys)]
    names_of, label = np.unique(np.asarray(keys), return_inverse=True)
    return label.reshape(-1), list(names_of)


def _components(A, inner_rows, n):
    """Each column's connected component over the rows ``inner_rows``
    (columns in none of them get components of their own) and whether a
    column is in some inner row."""
    K = A[inner_rows]
    pattern = sp.csr_matrix(
        (np.ones(K.nnz, np.int8), K.indices, K.indptr), shape=(inner_rows.size, n)
    )
    graph = sp.bmat([[None, pattern], [pattern.T, None]], format="csr")
    _, label = csgraph.connected_components(graph, directed=False)
    covered = np.zeros(n, bool)
    covered[K.indices] = True
    return label[inner_rows.size:], covered


def _merge(blocks, weights, max_blocks):
    """At most ``max_blocks`` blocks: the heaviest first, each into the
    lightest bin (LPT)."""
    if len(blocks) <= max_blocks:
        return blocks
    order = np.argsort([-w for w in weights])
    bins = [[] for _ in range(max_blocks)]
    load = np.zeros(max_blocks)
    for k in order:
        b = int(np.argmin(load))
        bins[b].append(blocks[k])
        load[b] += weights[k]
    return [np.concatenate(b) for b in bins if b]


def score(mip, decomposition, kinds=None, objective="white"):
    """A decomposition's score and stats. ``objective="white"``: GCG's
    max-white score. ``"lagrange"``: the share of the area off the
    blocks (the border not charged as area: it only costs multipliers),
    times ``0.25 + 0.75 h`` and ``1 - border share / 2``, with ``h`` the share of the blocks' rows of a hard type (knapsack or
    other: not precedence, set partitioning, covering or packing), given
    ``kinds`` (``row_kinds``). Blocks of easy rows alone (assignment
    rows, precedences) often have integral LPs, so their Lagrangian bound
    is the LP's."""
    m, n = mip.A.shape
    area = sum(int(r.size) * int(c.size) for c, r in
               zip(decomposition.blocks, decomposition.block_rows))
    border = int(decomposition.linking.size)
    white = 1.0 - (area + border * n) / max(1.0, float(m) * n)
    real = [c for c, r in zip(decomposition.blocks, decomposition.block_rows) if r.size]
    stats = {
        "blocks": len(real),
        "linking_rows": border,
        "border_share": border / max(1, m),
        "largest_block_share": max((c.size for c in real), default=0) / max(1, n),
    }
    if kinds is not None:
        inner = np.concatenate([r for r in decomposition.block_rows] or [np.zeros(0, np.int64)])
        hard = np.isin(kinds[inner], (ROW_KINDS.index("knapsack"), ROW_KINDS.index("other")))
        stats["hard_share"] = float(hard.mean()) if inner.size else 0.0
        if objective == "lagrange":
            # The border costs multipliers, not area: off the blocks' area,
            # weighted by hard rows and lightly by the border's share.
            outside = 1.0 - area / max(1.0, float(m) * n)
            white = (outside * (0.25 + 0.75 * stats["hard_share"])
                     * (1.0 - 0.5 * stats["border_share"]))
    return white, stats


class _Collector:
    """The candidates, deduplicated by their column partition."""

    def __init__(self, mip, max_blocks, max_border_share, max_block_share, min_blocks,
                 objective="white"):
        self.mip = mip
        self.objective = objective
        self.kinds = row_kinds(mip)
        self.max_blocks = max_blocks
        self.max_border_share = max_border_share
        self.max_block_share = max_block_share
        self.min_blocks = min_blocks
        self.found = {}
        self.A = sp.csr_matrix(mip.A)
        self.nnz_col = np.diff(sp.csc_matrix(mip.A).indptr)

    def from_labels(self, label, covered, detector, detail):
        """A candidate from per-column labels: covered columns grouped by
        label, the rest in one block with no rows."""
        n = label.size
        cols = np.flatnonzero(covered)
        if cols.size == 0:
            return
        _, inverse = np.unique(label[cols], return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        bounds = np.flatnonzero(np.diff(inverse[order])) + 1
        blocks = np.split(cols[order], bounds)
        if len(blocks) < self.min_blocks:
            return
        weights = [float(self.nnz_col[b].sum()) for b in blocks]
        blocks = _merge(blocks, weights, self.max_blocks)
        loose = np.flatnonzero(~covered)
        if loose.size:
            blocks.append(loose)
        self.from_partition(blocks, detector, detail)

    def from_partition(self, blocks, detector, detail):
        mip = self.mip
        m, n = mip.A.shape
        blocks = [np.sort(np.asarray(b, np.int64)) for b in blocks if len(b)]
        key = hash(tuple(sorted(int(b[0]) * 1_000_003 + b.size for b in blocks)))
        if key in self.found:
            return
        d = decomposition_from_partition(mip, blocks)
        white, stats = score(mip, d, self.kinds, self.objective)
        if (
            stats["blocks"] < self.min_blocks
            or stats["border_share"] > self.max_border_share
            or stats["largest_block_share"] > self.max_block_share
        ):
            return
        self.found[key] = Candidate(d, detector, detail, white, stats)


def _detect_connected(col, budget):
    m, n = col.A.shape
    lengths = np.diff(col.A.indptr)
    label, covered = _components(col.A, np.flatnonzero(lengths > 0), n)
    col.from_labels(label, covered, "connected", "no border")


def _detect_long_rows(col, budget, quantiles=(99.9, 99.5, 99.0, 98.0, 95.0, 90.0, 80.0)):
    m, n = col.A.shape
    lengths = np.diff(col.A.indptr)
    if m < 2:
        return
    seen = set()
    for q in quantiles:
        if time.monotonic() > budget:
            return
        threshold = max(3.0, float(np.percentile(lengths, q)))
        border = lengths >= threshold
        if border.sum() in seen or not border.any():
            continue
        seen.add(int(border.sum()))
        inner = np.flatnonzero(~border & (lengths > 0))
        label, covered = _components(col.A, inner, n)
        col.from_labels(label, covered, "long_rows", f">= {threshold:g} entries")


def _detect_row_class(col, budget, max_pairs_classes=12):
    m, n = col.A.shape
    lengths = np.diff(col.A.indptr)
    label, names = row_classes(col.mip)
    k = len(names)
    if k < 2:
        return
    tries = [(a,) for a in range(k)]
    if k <= max_pairs_classes:
        tries += [(a, b) for a in range(k) for b in range(a + 1, k)]
    share = np.bincount(label, minlength=k) / max(1, m)
    for classes in tries:
        if time.monotonic() > budget:
            return
        if share[list(classes)].sum() > col.max_border_share:
            continue
        border = np.isin(label, classes)
        inner = np.flatnonzero(~border & (lengths > 0))
        comp, covered = _components(col.A, inner, n)
        col.from_labels(comp, covered, "row_class", " + ".join(names[c] for c in classes))


def _detect_column_dim(col, budget, families=3, max_levels=1024):
    mip = col.mip
    if not getattr(mip, "col_names", None):
        return
    from . import jaddle_lns

    structure = jaddle_lns.name_structure(mip)
    if not structure.named:
        return
    n = mip.c.size
    for family in structure.families[:families]:
        for d in range(family.arity):
            if time.monotonic() > budget:
                return
            levels = family.levels[d]
            if not 2 <= levels.size <= max_levels:
                continue
            label = np.full(n, -1, np.int64)
            label[family.cols] = family.idx[:, d]
            blocks = [family.cols[family.idx[:, d] == v] for v in levels]
            weights = [float(col.nnz_col[b].sum()) for b in blocks]
            blocks = _merge(blocks, weights, col.max_blocks)
            rest = np.flatnonzero(label < 0)
            if rest.size:
                blocks.append(rest)
            col.from_partition(blocks, "column_dim", f"{family.name}[{d}] ({levels.size} values)")


def _refine(R, label, k, capacity, passes=6):
    """Greedy moves of columns between blocks: each pass, a column moves to
    the block where the most of its rows would become internal, less those
    it would break, best gains first, within ``capacity`` columns a block.
    Returns the labels with the fewest linking rows seen."""
    m, n = R.shape
    size = np.diff(R.indptr).astype(np.float64)
    RT = R.T.tocsr()

    def linking(lab):
        H = (R @ sp.csr_matrix((np.ones(n), (np.arange(n), lab)), shape=(n, k))).toarray()
        return H, int(np.count_nonzero((H > 0).sum(axis=1) > 1))

    H, best_cut = linking(label)
    best = label.copy()
    for _ in range(passes):
        internal = (H.max(axis=1) == size) & (size > 0)
        near = sp.csr_matrix((H == (size - 1)[:, None]) & (size[:, None] > 1))
        gain = (RT @ near).toarray()  # rows that would turn internal in b
        loss = RT @ internal.astype(np.float64)  # rows internal now
        gain[np.arange(n), label] = -np.inf
        target = np.argmax(gain, axis=1)
        delta = gain[np.arange(n), target] - loss
        movers = np.flatnonzero(delta > 0)
        if movers.size == 0:
            break
        movers = movers[np.argsort(-delta[movers], kind="stable")]
        counts = np.bincount(label, minlength=k)
        new = label.copy()
        for j in movers:
            b = target[j]
            if counts[b] < capacity:
                counts[b] += 1
                counts[new[j]] -= 1
                new[j] = b
        label = new
        H, cut = linking(label)
        if cut < best_cut:
            best_cut, best = cut, label.copy()
    return best


def _detect_partition(col, budget, ks=(2, 4, 8, 16, 32), long_row=64,
                      imbalance=1.2, max_dense=3e7):
    m, n = col.A.shape
    if n < 4:
        return
    lengths = np.diff(col.A.indptr)
    short = np.flatnonzero((lengths >= 2) & (lengths <= long_row))
    if short.size == 0:
        return
    K = col.A[short]
    R = sp.csr_matrix((np.ones(K.nnz), K.indices, K.indptr), shape=(short.size, n))
    graph = sp.bmat([[None, R], [R.T, None]], format="csr")
    order = csgraph.reverse_cuthill_mckee(graph, symmetric_mode=True)
    order = order[order >= short.size] - short.size  # the columns, in RCM order
    covered = np.zeros(n, bool)
    covered[R.indices] = True
    order = order[covered[order]]
    for k in ks:
        if time.monotonic() > budget or k > order.size // 2:
            return
        label = np.full(n, -1, np.int64)
        label[order] = np.minimum(np.arange(order.size) * k // order.size, k - 1)
        if short.size * k <= max_dense:
            sub = np.flatnonzero(covered)
            lab = _refine(R[:, sub].tocsr(), label[sub], k,
                          capacity=int(np.ceil(imbalance * sub.size / k)))
            label[sub] = lab
        col.from_labels(label, covered, "partition", f"k={k}")


DETECTORS = {
    "connected": _detect_connected,
    "long_rows": _detect_long_rows,
    "row_class": _detect_row_class,
    "column_dim": _detect_column_dim,
    "partition": _detect_partition,
}


def detect(
    mip,
    detectors=None,
    time_limit=30.0,
    max_blocks=64,
    max_border_share=0.9,
    max_block_share=0.8,
    min_blocks=2,
    objective="white",
    verbose=False,
):
    """
    Decompositions of ``mip``, best first (a list of ``Candidate``).

    ``detectors``: names from ``DETECTORS`` (default all), each given an
    equal share of ``time_limit`` and the time the earlier ones left.
    ``max_blocks``: blocks past this are merged. A candidate needs at least
    ``min_blocks`` blocks with rows, at most ``max_border_share`` of the rows
    in the border and no block over ``max_block_share`` of the columns.
    ``objective``: the ranking, ``"white"`` (GCG's max-white) or
    ``"lagrange"`` (weighted towards blocks with hard rows; ``score``).
    """
    if objective not in ("white", "lagrange"):
        raise ValueError(f"objective must be 'white' or 'lagrange', not {objective!r}")
    names = list(DETECTORS) if detectors is None else list(detectors)
    for name in names:
        if name not in DETECTORS:
            raise ValueError(f"unknown detector {name!r}; choose from {sorted(DETECTORS)}")
    col = _Collector(mip, max_blocks, max_border_share, max_block_share, min_blocks,
                     objective)
    start = time.monotonic()
    for i, name in enumerate(names):
        left = start + time_limit - time.monotonic()
        if left <= 0:
            break
        began = time.monotonic()
        DETECTORS[name](col, began + left / (len(names) - i))
        if verbose:
            print(f"  detector {name}: {time.monotonic() - began:.2f}s, "
                  f"{len(col.found)} candidates so far")
    return sorted(col.found.values(), key=lambda c: -c.score)


def best_decomposition(mip, **options):
    """The best-scoring ``Decomposition`` of ``detect``, or ``None``."""
    found = detect(mip, **options)
    return found[0].decomposition if found else None
