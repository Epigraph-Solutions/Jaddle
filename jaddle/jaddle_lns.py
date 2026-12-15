"""
Learned LNS library: structured neighbourhoods that outlive a run.

Most primal progress on hard models has come from LNS neighbourhoods that
follow the model's structure: rmine's period windows and region-by-period
bands, bab3's 72-slot time windows and 3-crew sets, allcolor's pack subsets.
They were written by hand for one run and lost after it. This module turns
them into small JSON specs kept in a library, matches the specs to a new
model's structure, and picks among them with a bandit.

* ``name_structure(mip_or_names, A=None, is_int=None)`` reads the model's
  index families from its column names (``x_12_7``, ``x(12,7)``,
  ``x[12][7]``): a prefix and its integer index dimensions. Models without
  names (``c0, c1, ...``, a presolved model) get one family over the column
  order, and the ``rows`` kind (constraint neighbourhoods) still applies.
* A spec is a dict: ``{"kind": "window" | "block" | "band" | "rows" |
  "changed", ...}`` with its sizes as fractions of the dimension it
  works on, so it carries over to a larger or smaller instance. Its family
  is a role (index arity and the rank of its dimensions by size), not a
  literal name, and ``Library.candidates`` binds it to each fitting family
  of the new model.
* ``Library`` is a JSON file (default ``~/.jaddle/lns_library.json``,
  ``JADDLE_LNS_LIBRARY`` overrides) merged over the seed specs shipped in
  ``jaddle/data/lns_seed.json``, with running stats per spec.
* ``Bandit`` runs UCB1 over the bound specs (arms), rewarding relative
  objective gain per second. An arm whose jobs keep proving their box holds
  nothing better grows; one whose jobs keep timing out shrinks.
* ``run(model, x0, ...)`` is a parallel HiGHS LNS loop over the library's
  arms for scripts (COGNITO's workers); ``save_spec`` adds a neighbourhood
  found in a session to the library.

``solve(..., lns_library=...)`` runs the same arms on the search's sub-MIP
lane (``_BranchAndBound.library_lns``).
"""

import hashlib
import json
import math
import os
import re
import threading
import time

import numpy as np

_SEED_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "lns_seed.json")
KINDS = ("window", "block", "band", "rows", "changed")
# A box freeing more than this share of the decision integers is not an LNS
# neighbourhood any more: the arm shrinks instead of submitting it.
MAX_FREE_SHARE = 0.5
# Bound arms per spec: its role is tried on at most this many families
# (largest first).
_FAMILIES_PER_SPEC = 3
# Size changes on a proof (grow) and a time-out (shrink).
_GROW, _SHRINK = 1.5, 1.0 / 1.5
# Pseudo-calls of the global rate in a context's estimate (``Library.prior``).
CONTEXT_SHRINK = 5.0
_ANON = re.compile(r"^[cCxX]?\d+$")
_INT_TOKEN = re.compile(r"-?\d+")


def default_path():
    """The user's library file: ``JADDLE_LNS_LIBRARY`` or
    ``~/.jaddle/lns_library.json``."""
    return os.environ.get("JADDLE_LNS_LIBRARY") or os.path.join(
        os.path.expanduser("~"), ".jaddle", "lns_library.json"
    )


# ---------------------------------------------------------------- structure


class Family:
    """Columns sharing a name prefix and an index arity: ``cols`` (indices
    into the model), ``idx`` (``len(cols) x arity`` index values),
    ``levels`` (the sorted distinct values of each dimension)."""

    def __init__(self, name, cols, idx):
        self.name = name
        self.cols = np.asarray(cols, np.int64)
        self.idx = np.asarray(idx, np.int64).reshape(len(self.cols), -1)
        self.levels = [np.unique(self.idx[:, d]) for d in range(self.arity)]

    @property
    def arity(self):
        return self.idx.shape[1]

    def sizes(self):
        return [len(v) for v in self.levels]

    def dim_by_rank(self, rank):
        """The dimension with the ``rank``-th most levels (0: most); ties
        keep the name's order."""
        order = sorted(range(self.arity), key=lambda d: -len(self.levels[d]))
        return order[min(int(rank), self.arity - 1)]

    def __repr__(self):
        return f"Family({self.name!r}, {len(self.cols)} cols, sizes {self.sizes()})"


class Structure:
    """A model's families (``name_structure``), with its integer mask and
    (optionally) its CSR rows and CSC columns for ``rows`` and coupling."""

    def __init__(self, families, n, is_int, A=None, named=True,
                 row_lower=None, row_upper=None, lower=None, upper=None):
        self.families = families
        self.n = int(n)
        self.is_int = np.asarray(is_int, bool)
        self.named = named
        self.A = None if A is None else A.tocsr()
        self.AT = None if A is None else A.tocsc()
        self.row_types = (
            None if self.A is None or row_lower is None
            else row_type_shares(self.A, row_lower, row_upper, self.is_int, lower, upper)
        )
        # Each family's time-like dimension (``time_dimension``): the
        # dimension and the share of its short rows that link t to t+1.
        self.time = {}
        if self.A is not None:
            for f in families:
                if named and f.name != "_col":
                    found = time_dimension(self.A, f, self.n)
                    if found is not None:
                        self.time[f.name] = found

    def dominant_row_type(self):
        """The row type with the largest share (``row_type_shares``), or
        ``None`` without rows."""
        if not self.row_types:
            return None
        return max(ROW_TYPES, key=lambda k: self.row_types.get(k, 0.0))

    def has_time(self):
        return bool(self.time)

    def int_share(self, family):
        total = max(1, int(self.is_int.sum()))
        return float(self.is_int[family.cols].sum()) / total

    def signature(self):
        """The context key for the library's per-structure stats: the (up
        to) three largest families, each as its arity and its dimensions'
        sizes in powers of two (largest first), e.g. ``"2:10x3"`` for
        rmine11 (1,331 blocks x 11 periods). A model without names is
        ``"anon:n<log2 columns>"``."""
        rows = self.dominant_row_type()
        tail = (f"|rows:{rows}" if rows else "") + ("|t" if self.has_time() else "")
        if not self.named:
            return f"anon:n{int(round(math.log2(max(2, self.n))))}" + tail
        parts = []
        for f in self.families[:3]:
            sizes = sorted(f.sizes(), reverse=True)
            parts.append(f"{f.arity}:" + "x".join(str(int(round(math.log2(max(1, v))))) for v in sizes))
        return "|".join(parts) + tail

    def summary(self):
        out = []
        for f in self.families:
            entry = {"name": f.name, "cols": int(len(f.cols)), "sizes": f.sizes(),
                     "int_share": round(self.int_share(f), 4)}
            if f.name in self.time:
                d, share = self.time[f.name]
                entry["time_dim"] = int(d)
                entry["time_share"] = round(float(share), 4)
            out.append(entry)
        return out

    def features(self):
        """The context features: row-type shares, whether some family has a
        time-like dimension, and the signature built from them."""
        return {"row_types": self.row_types, "time": self.has_time(),
                "signature": self.signature()}


def _split_name(name):
    """``("x", (12, 7))`` for ``x_12_7``, ``x(12,7)``, ``x[12][7]``;
    non-integer index tokens stay in the prefix (``flow_a_3`` gives
    ``("flow_a", (3,))``)."""
    tokens = re.split(r"[_,()\[\]\s.#:]+", name)
    prefix, ints = [], []
    for t in tokens:
        if not t:
            continue
        if _INT_TOKEN.fullmatch(t):
            ints.append(int(t))
        else:
            # A token like "x12" or "t3" carries an index too.
            m = re.fullmatch(r"([A-Za-z]+)(-?\d+)", t)
            if m:
                prefix.append(m.group(1))
                ints.append(int(m.group(2)))
            else:
                prefix.append(t)
    return "_".join(prefix) or "_", tuple(ints)


ROW_TYPES = ("precedence", "partition", "cover", "packing", "knapsack", "other")
# Rows sampled for the features (the share estimates settle long before).
_FEATURE_ROWS = 20000
# Rows longer than this are not looked at for t/t+1 links.
_TIME_ROW_MAX = 8
# A dimension is time-like when at least ``_TIME_MIN_SHARE`` of the
# family's short rows that vary in it alone link an index to the next one,
# and those rows are at least ``_TIME_MIN_ROWS`` of its short rows.
_TIME_MIN_SHARE = 0.5
_TIME_MIN_ROWS = 0.02


def row_type_shares(A, row_lower, row_upper, is_int, lower=None, upper=None, seed=0):
    """The shares of the rows of each type in ``ROW_TYPES`` (a sample of
    at most ``_FEATURE_ROWS``):

    * ``precedence``: two entries of opposite sign (``x_i <= x_j``);
    * ``partition`` / ``cover`` / ``packing``: binaries with coefficient
      1, ``= 1`` / ``>= 1`` / ``<= 1``;
    * ``knapsack``: a ``<=`` row (or ``>=`` mirrored) with coefficients of
      one sign over integers, not one of the above;
    * ``other``: the rest (mixed signs, continuous columns, equalities).
    """
    A = A.tocsr()
    m = A.shape[0]
    counts = dict.fromkeys(ROW_TYPES, 0)
    if m == 0:
        return {k: 0.0 for k in ROW_TYPES}
    rows = np.arange(m)
    if m > _FEATURE_ROWS:
        rows = np.sort(np.random.default_rng(seed).choice(m, _FEATURE_ROWS, replace=False))
    is_int = np.asarray(is_int, bool)
    binary = is_int.copy()
    if lower is not None and upper is not None:
        binary &= (np.asarray(lower) >= 0) & (np.asarray(upper) <= 1)
    rl, ru = np.asarray(row_lower, float), np.asarray(row_upper, float)
    for r in rows:
        lo, hi = A.indptr[r], A.indptr[r + 1]
        if hi == lo:
            continue
        cols, vals = A.indices[lo:hi], A.data[lo:hi]
        a, b = rl[r], ru[r]
        if hi - lo == 2 and vals[0] * vals[1] < 0:
            kind = "precedence"
        elif np.all(binary[cols]) and np.allclose(np.abs(vals), np.abs(vals[0])) and (
            np.all(vals > 0) or np.all(vals < 0)
        ):
            scale = vals[0]
            a, b = sorted((a / scale, b / scale))
            if abs(a - 1) < 1e-9 and abs(b - 1) < 1e-9:
                kind = "partition"
            elif abs(a - 1) < 1e-9:
                kind = "cover"
            elif abs(b - 1) < 1e-9:
                kind = "packing"
            else:
                kind = "knapsack"
        elif np.all(is_int[cols]) and (np.all(vals > 0) or np.all(vals < 0)) and (
            not np.isfinite(a) or not np.isfinite(b)
        ):
            kind = "knapsack"
        else:
            kind = "other"
        counts[kind] += 1
    total = max(1, sum(counts.values()))
    return {k: counts[k] / total for k in ROW_TYPES}


def time_dimension(A, family, n, seed=0):
    """The family's time-like dimension. Among its short rows (at most
    ``_TIME_ROW_MAX`` entries, two or more in the family), those whose
    family columns differ in one dimension alone are sorted by that
    dimension; the time-like one is where most such rows hold exactly two
    consecutive values, as stock balances, precedences over periods and
    ``x_t <= x_{t+1}`` do. Returns ``(dim, share)`` when the share is at
    least ``_TIME_MIN_SHARE``, else ``None``."""
    if family.arity == 0:
        return None
    A = A.tocsr()
    pos = np.full(n, -1, np.int64)
    pos[family.cols] = np.arange(len(family.cols))
    lengths = np.diff(A.indptr)
    rows = np.flatnonzero((lengths >= 2) & (lengths <= _TIME_ROW_MAX))
    if rows.size > _FEATURE_ROWS:
        rows = np.random.default_rng(seed).choice(rows, _FEATURE_ROWS, replace=False)
    hits = np.zeros(family.arity)
    varies = np.zeros(family.arity)  # rows whose family columns differ in d alone
    seen = 0
    for r in rows:
        p = pos[A.indices[A.indptr[r]:A.indptr[r + 1]]]
        p = p[p >= 0]
        if p.size < 2:
            continue
        seen += 1
        idx = family.idx[p]
        differ = ~np.all(idx == idx[0], axis=0)
        if differ.sum() != 1:
            continue
        d = int(np.flatnonzero(differ)[0])
        varies[d] += 1
        # Exactly two consecutive values: a t/t+1 link, not a sum over an
        # index (0, 1, 2) or a link between unrelated values (blocks 0, 122).
        values = np.unique(idx[:, d])
        if values.size == 2 and values[1] - values[0] == 1:
            hits[d] += 1
    if seen == 0:
        return None
    share = np.where(varies > 0, hits / np.maximum(varies, 1), 0.0)
    # Enough such rows to be a pattern, not a coincidence.
    share[varies < _TIME_MIN_ROWS * seen] = 0.0
    d = int(np.argmax(share))
    return (d, float(share[d])) if share[d] >= _TIME_MIN_SHARE else None


def name_structure(model, A=None, is_int=None, names=None, min_cols=2):
    """The index families of ``model`` (a ``MIP``; its ``col_names`` when
    set) or of ``names`` with ``A`` and ``is_int``. Families hold at least
    ``min_cols`` columns, at least one integer, and one or more index
    dimensions. Without usable names the result has one family ``_col``
    over the column order (``Structure.named`` False)."""
    row_lower = row_upper = lower = upper = None
    if model is not None:
        A = getattr(model, "A", A)
        is_int = model.integrality if is_int is None else is_int
        names = getattr(model, "col_names", None) if names is None else names
        row_lower = getattr(model, "row_lower", None)
        row_upper = getattr(model, "row_upper", None)
        lower, upper = getattr(model, "lower", None), getattr(model, "upper", None)
    is_int = np.asarray(is_int, bool)
    n = is_int.size
    families = []
    named = bool(names) and len(names) == n and not all(
        _ANON.match(str(s)) for s in names[: min(n, 200)]
    )
    if named:
        groups = {}
        for j, s in enumerate(names):
            prefix, ints = _split_name(str(s))
            if ints:
                groups.setdefault((prefix, len(ints)), ([], []))
                groups[(prefix, len(ints))][0].append(j)
                groups[(prefix, len(ints))][1].append(ints)
        for (prefix, arity), (cols, idx) in sorted(groups.items()):
            cols = np.asarray(cols, np.int64)
            if len(cols) >= min_cols and is_int[cols].any():
                families.append(Family(prefix, cols, idx))
        families.sort(key=lambda f: -int(is_int[f.cols].sum()))
    if not families:
        cols = np.arange(n, dtype=np.int64)
        families = [Family("_col", cols, cols.reshape(-1, 1))]
        named = False
    return Structure(families, n, is_int, A=A, named=named, row_lower=row_lower,
                     row_upper=row_upper, lower=lower, upper=upper)


# ---------------------------------------------------------------- specs


def spec_id(spec):
    """A short stable id for ``spec`` (its kind and parameters, not its
    stats or notes)."""
    keep = {k: v for k, v in spec.items() if k not in ("note", "origin")}
    text = json.dumps(keep, sort_keys=True)
    return hashlib.sha1(text.encode()).hexdigest()[:10]


def validate(spec):
    """Raise ``ValueError`` for a spec ``Arm`` cannot draw from."""
    kind = spec.get("kind")
    if kind not in KINDS:
        raise ValueError(f"spec kind {kind!r} not one of {KINDS}")
    if kind in ("window", "block", "band"):
        if int(spec.get("arity", 1)) < (2 if kind == "band" else 1):
            raise ValueError(f"{kind} needs arity >= {2 if kind == 'band' else 1}")
    return spec


def _size(frac, absolute, levels, scale):
    if absolute:
        base = float(absolute)
    else:
        base = float(frac) * levels
    return int(max(1, min(levels, round(base * scale))))


class Arm:
    """A spec bound to one family of a ``Structure`` (``None`` for the
    kinds that need none), with its own size ``scale`` and counts."""

    def __init__(self, spec, family, structure):
        self.spec = spec
        self.id = spec_id(spec)
        self.family = family
        self.structure = structure
        self.scale = 1.0
        self.calls = self.finds = self.proofs = self.timeouts = 0
        self.pending = 0  # jobs drawn from this arm and still running
        self.gain = 0.0  # relative objective gain, summed
        self.seconds = 0.0
        self.last_free = None  # the free columns of the last draw (merge replay)

    @property
    def label(self):
        s = self.spec
        fam = self.family.name if self.family is not None else "-"
        parts = [s["kind"], fam]
        for key in ("dim", "dim_rank", "dims_rank", "width_frac", "k_frac", "k", "width", "radius"):
            if key in s:
                parts.append(f"{key}={s[key]}")
        if s.get("coupled"):
            parts.append("coupled")
        return " ".join(map(str, parts)) + f" x{self.scale:.2f}"

    # -- drawing a neighbourhood

    def free_columns(self, center, rng, previous=None):
        """The integer columns this arm frees around ``center`` (a draw);
        ``previous`` (an earlier incumbent) for ``changed``."""
        s, st = self.spec, self.structure
        kind = s["kind"]
        if kind == "rows":
            free = self._rows(rng)
        elif kind == "changed":
            free = self._changed(center, previous)
        else:
            free = self._index(rng)
        if free is None or free.size == 0:
            return None
        if s.get("coupled") and st.A is not None:
            free = self._couple(free)
        free = free[st.is_int[free]]
        return np.unique(free) if free.size else None

    def _index(self, rng):
        s, f = self.spec, self.family
        kind = s["kind"]
        if kind == "band":
            ra, rb = s.get("dims_rank", [0, 1])
            da, db = f.dim_by_rank(ra), f.dim_by_rank(rb)
            if da == db:
                return None
            ka = _size(s.get("k_frac", 0.1), s.get("k"), len(f.levels[da]), self.scale)
            wb = _size(s.get("width_frac", 0.2), s.get("width"), len(f.levels[db]), self.scale)
            pick = rng.choice(f.levels[da], size=ka, replace=False)
            lb = f.levels[db]
            start = int(rng.integers(0, len(lb) - wb + 1))
            mask = np.isin(f.idx[:, da], pick) & np.isin(f.idx[:, db], lb[start:start + wb])
            return f.cols[mask]
        if s.get("dim") == "time":
            if f.name not in self.structure.time:
                return None
            d = self.structure.time[f.name][0]
        else:
            d = f.dim_by_rank(s.get("dim_rank", 0))
        levels = f.levels[d]
        if kind == "window":
            w = _size(s.get("width_frac", 0.2), s.get("width"), len(levels), self.scale)
            start = int(rng.integers(0, len(levels) - w + 1))
            chosen = levels[start:start + w]
        else:  # block
            k = _size(s.get("k_frac", 0.1), s.get("k"), len(levels), self.scale)
            chosen = rng.choice(levels, size=k, replace=False)
        return f.cols[np.isin(f.idx[:, d], chosen)]

    def _rows(self, rng):
        st, s = self.structure, self.spec
        if st.A is None or st.A.shape[0] == 0:
            return None
        A = st.A
        lengths = np.diff(A.indptr)
        family_cols = None if self.family is None else self.family.cols
        rows = np.flatnonzero(lengths > 0)
        if family_cols is not None:
            hit = np.asarray(A[:, family_cols].getnnz(axis=1)).ravel() > 0
            rows = np.flatnonzero(hit & (lengths > 0))
        if rows.size == 0:
            return None
        k = _size(s.get("k_frac", 0.0), s.get("k", 3), rows.size, self.scale)
        pick = rng.choice(rows, size=k, replace=False)
        cols = np.concatenate([A.indices[A.indptr[r]:A.indptr[r + 1]] for r in pick])
        if family_cols is not None:
            cols = cols[np.isin(cols, family_cols)]
        return cols.astype(np.int64)

    def _changed(self, center, previous):
        if previous is None:
            return None
        f = self.family
        st = self.structure
        diff = np.flatnonzero(st.is_int & (np.abs(np.asarray(center) - np.asarray(previous)) > 0.5))
        if diff.size == 0:
            return None
        radius = int(round(self.spec.get("radius", 1) * self.scale))
        if f is None or not st.named:
            lo = np.clip(diff - radius, 0, st.n - 1)
            hi = np.clip(diff + radius, 0, st.n - 1)
            mark = np.zeros(st.n + 1, np.int64)
            np.add.at(mark, lo, 1)
            np.add.at(mark, hi + 1, -1)
            return np.flatnonzero(np.cumsum(mark)[: st.n] > 0)
        # Within the family: every index within ``radius`` (per dimension)
        # of a changed column.
        pos = np.flatnonzero(np.isin(f.cols, diff))
        if pos.size == 0:
            return None
        near = np.zeros(len(f.cols), bool)
        for p in pos[:256]:
            near |= np.all(np.abs(f.idx - f.idx[p]) <= radius, axis=1)
        return f.cols[near]

    def _couple(self, free):
        """Add the integer columns sharing a row with ``free``, but only rows
        of at most 64 entries: a long row (a budget, a capacity) would free
        the whole model."""
        st = self.structure
        A, AT = st.A, st.AT
        rows = np.unique(np.concatenate([AT.indices[AT.indptr[j]:AT.indptr[j + 1]] for j in free]))
        if rows.size == 0:
            return free
        rows = rows[np.diff(A.indptr)[rows] <= 64]
        if rows.size == 0:
            return free
        more = np.concatenate([A.indices[A.indptr[r]:A.indptr[r + 1]] for r in rows])
        return np.unique(np.concatenate([free, more]))

    # -- adapting

    def release(self, empty_draw=False):
        """Undo a pick that ran no job; ``empty_draw`` counts it as a pull
        (a draw that freed nothing)."""
        self.pending = max(0, self.pending - 1)
        if empty_draw:
            self.calls += 1

    def record(self, gain_rel, proven, timed_out, seconds):
        self.pending = max(0, self.pending - 1)
        self.calls += 1
        self.seconds += float(seconds)
        if gain_rel > 0:
            self.finds += 1
            self.gain += float(gain_rel)
        elif proven:
            self.proofs += 1
            self.scale = min(self.scale * _GROW, 64.0)
        elif timed_out:
            self.timeouts += 1
            self.scale = max(self.scale * _SHRINK, 1.0 / 64.0)

    def stats(self):
        return {"id": self.id, "label": self.label, "calls": self.calls,
                "finds": self.finds, "proofs": self.proofs, "timeouts": self.timeouts,
                "gain_rel": self.gain, "seconds": round(self.seconds, 3),
                "scale": round(self.scale, 4)}


def box(arm, structure, center, lower, upper, decision, rng, previous=None,
        free=None, max_free_share=MAX_FREE_SHARE):
    """The box of ``arm``'s draw around ``center``: the decision integers it
    frees keep ``[lower, upper]``, every other decision integer is fixed at
    ``center`` (rounded, clipped), and continuous columns keep the base box.
    ``free`` replays an earlier draw. Returns ``(lower, upper, free)`` or
    ``None`` when the draw frees nothing, or more than ``max_free_share`` of
    the decision integers (the arm then shrinks)."""
    if free is None:
        free = arm.free_columns(center, rng, previous)
    if free is None or free.size == 0:
        return None
    free = free[decision[free]]
    total = max(1, int(decision.sum()))
    if free.size == 0:
        return None
    if free.size > max_free_share * total:
        arm.scale = max(arm.scale * _SHRINK, 1.0 / 64.0)
        return None
    value = np.clip(np.round(np.asarray(center, np.float64)), lower, upper)
    fix = decision.copy()
    fix[free] = False
    lo = np.where(fix, value, lower)
    hi = np.where(fix, value, upper)
    return lo, hi, free


# ---------------------------------------------------------------- library


class Library:
    """The seed specs (``jaddle/data/lns_seed.json``) and the user's own
    (``path``, default ``default_path()``), each entry
    ``{"id", "spec", "origin", "stats": {calls, finds, gain_rel, seconds}}``.
    The user's entries override seeds with the same id. ``seed=False``
    leaves the seeds out."""

    # Subclasses (``jaddle_cuts_lib.CutLibrary``) set their own seed file,
    # default path and spec check.
    SEED_PATH = _SEED_PATH

    @staticmethod
    def default_path():
        return default_path()

    @staticmethod
    def validate_spec(spec):
        return validate(spec)

    def __init__(self, path=None, seed=True):
        self.path = path or self.default_path()
        self.entries = {}
        self._lock = threading.Lock()
        if seed and os.path.exists(self.SEED_PATH):
            for e in self._read(self.SEED_PATH):
                e.setdefault("origin", "seed")
                self.entries[e["id"]] = e
        if os.path.exists(self.path):
            for e in self._read(self.path):
                self.entries[e["id"]] = e

    def _read(self, path):
        with open(path) as fh:
            data = json.load(fh)
        out = []
        for e in data.get("specs", []):
            spec = self.validate_spec(dict(e["spec"]))
            e = dict(e, spec=spec, id=e.get("id") or spec_id(spec))
            e.setdefault("stats", {})
            out.append(e)
        return out

    def specs(self):
        return [e["spec"] for e in self.entries.values()]

    def add(self, spec, origin=None, note=None, stats=None):
        """Add (or update) ``spec``; returns its id. Not written until
        ``save``."""
        spec = self.validate_spec(dict(spec))
        sid = spec_id(spec)
        with self._lock:
            e = self.entries.get(sid) or {"id": sid, "spec": spec, "stats": {}}
            if origin:
                e["origin"] = origin
            if note:
                e["note"] = note
            e.setdefault("created", time.strftime("%Y-%m-%d"))
            for key, value in (stats or {}).items():
                e["stats"][key] = e["stats"].get(key, 0) + value
            self.entries[sid] = e
        return sid

    def record(self, sid, calls=0, finds=0, gain_rel=0.0, seconds=0.0, context=None):
        """Add a run's results for spec ``sid`` to its global stats and, with
        ``context`` (``Structure.signature``), to that context's."""
        with self._lock:
            e = self.entries.get(sid)
            if e is None:
                return
            tables = [e["stats"]]
            if context is not None:
                tables.append(e.setdefault("by_context", {}).setdefault(context, {}))
            for st in tables:
                for key, value in (("calls", calls), ("finds", finds),
                                   ("gain_rel", gain_rel), ("seconds", seconds)):
                    st[key] = st.get(key, 0) + value

    def save(self):
        """Write every entry that is not a plain seed (or a seed with stats)
        to ``self.path`` atomically."""
        with self._lock:
            keep = [e for e in self.entries.values()
                    if e.get("origin") != "seed" or e["stats"].get("calls")]
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump({"version": 1, "specs": keep}, fh, indent=1, default=float)
            os.replace(tmp, self.path)

    def prior(self, sid, context=None):
        """Finds per call for spec ``sid``, a tabular contextual estimate:
        the global rate (from every run, 0.5 before any) is the prior that
        the ``context``'s own counts are shrunk towards, with weight
        ``CONTEXT_SHRINK`` pseudo-calls. A context with few runs leans on
        the global rate, one with many on its own. Used for untried arms'
        starting score."""
        e = self.entries.get(sid, {})
        g = e.get("stats", {})
        rate = (g.get("finds", 0) + 0.5) / (g.get("calls", 0) + 1.0)
        if context is None:
            return rate
        c = e.get("by_context", {}).get(context, {})
        return (c.get("finds", 0) + CONTEXT_SHRINK * rate) / (c.get("calls", 0) + CONTEXT_SHRINK)

    def prior_for(self, structure):
        """``prior`` bound to ``structure``'s context, for ``Bandit``."""
        context = structure.signature()
        return lambda sid: self.prior(sid, context)

    def candidates(self, structure):
        """The arms of every spec on ``structure``: an index spec is bound
        to up to ``_FAMILIES_PER_SPEC`` families of its arity or more
        (most integers first), ``rows`` to the whole model and to the
        largest families, ``changed`` to the whole model."""
        arms = []
        for e in self.entries.values():
            spec = e["spec"]
            kind = spec["kind"]
            if kind in ("rows", "changed"):
                arms.append(Arm(spec, None, structure))
                if kind == "rows" and structure.named:
                    for f in structure.families[:_FAMILIES_PER_SPEC - 1]:
                        arms.append(Arm(spec, f, structure))
                continue
            need = 2 if kind == "band" else 1
            want = int(spec.get("arity", need))
            fits = [f for f in structure.families if f.arity >= need]
            if spec.get("dim") == "time":
                fits = [f for f in fits if f.name in structure.time]
            fits.sort(key=lambda f: (f.arity != want, -int(structure.is_int[f.cols].sum())))
            for f in fits[:_FAMILIES_PER_SPEC]:
                arms.append(Arm(spec, f, structure))
        return arms


# ---------------------------------------------------------------- bandit


class Bandit:
    """UCB1 scores over ``arms`` (reward: relative objective gain per
    second, scaled by the largest seen), sampled through a softmax rather
    than maximised, so parallel jobs draw distinct arms without
    replacement (``pick``, ``sample``)."""

    def __init__(self, arms, prior=None, c=0.7, temperature=0.25, seed=0):
        self.arms = list(arms)
        self.prior = prior or (lambda sid: 0.5)
        self.c = c
        self.temperature = float(temperature)
        self.rng = np.random.default_rng(seed)
        self.best_rate = 1e-12

    def scores(self):
        """Each arm's UCB score: gain per second (over the best seen) plus
        the exploration term. An untried arm scores as if pulled once,
        plus its library prior, so new arms are drawn early."""
        total = sum(a.calls for a in self.arms)
        bonus = self.c * math.sqrt(math.log(total + 2))
        out = []
        for a in self.arms:
            if a.calls == 0:
                out.append(1.0 + bonus + self.prior(a.id))
            else:
                rate = a.gain / max(a.seconds, 1e-6) / self.best_rate
                out.append(rate + self.c * math.sqrt(math.log(total + 1) / a.calls))
        return np.array(out)

    def pick(self, rng=None):
        """Draw the next arm from the softmax of ``scores`` (temperature
        ``self.temperature``), without replacement among the running jobs:
        an arm with a job in flight is left out while any other is free.
        Filling ``k`` free slots is thus ``k`` draws without replacement.
        The arm counts as running (``pending``) until ``update`` or
        ``release``."""
        if not self.arms:
            return None
        rng = rng if rng is not None else self.rng
        idle = np.array([a.pending == 0 for a in self.arms])
        if not idle.any():
            idle[:] = True
        s = self.scores()
        w = np.where(idle, np.exp((s - s[idle].max()) / self.temperature), 0.0)
        arm = self.arms[int(rng.choice(len(self.arms), p=w / w.sum()))]
        arm.pending += 1
        return arm

    def sample(self, k, rng=None):
        """``k`` distinct arms (fewer when fewer are idle), drawn as ``pick``
        does, without replacement."""
        out = []
        for _ in range(int(k)):
            if out and all(a.pending for a in self.arms):
                break
            out.append(self.pick(rng))
        return out

    def update(self, arm, gain_rel, proven, timed_out, seconds):
        arm.record(gain_rel, proven, timed_out, seconds)
        if gain_rel > 0:
            self.best_rate = max(self.best_rate, gain_rel / max(seconds, 1e-6))

    def decay(self, gamma):
        """Scale every arm's calls, gain and seconds by ``gamma`` (discounted
        UCB, for rewards that drift: ``jaddle_nodesel``'s policies). An arm
        once pulled keeps a positive count, so it never scores as untried
        again. ``gamma`` 1 changes nothing."""
        gamma = float(gamma)
        if gamma == 1.0:
            return
        for a in self.arms:
            if a.calls:
                a.calls *= gamma
                a.gain *= gamma
                a.seconds *= gamma

    def stats(self):
        return [a.stats() for a in sorted(self.arms, key=lambda a: -a.gain)]


def relative_gain(before, after):
    """Objective improvement ``before - after`` (minimisation) over
    ``max(1, |before|)``."""
    if before is None or after is None or not after < before:
        return 0.0
    return float(before - after) / max(1.0, abs(float(before)))


# ---------------------------------------------------------------- scripts


def save_spec(spec, origin=None, note=None, gain_rel=0.0, calls=0, finds=0,
              seconds=0.0, path=None, model=None):
    """Add ``spec`` to the user's library (``path``) with what it achieved
    in a session, and write the library. ``model`` (a ``MIP`` or a path)
    files the results under its structure's context too. Returns the
    spec's id."""
    context = None
    if model is not None:
        from jaddle import jaddle_mip as jm

        mip = jm.from_highs(model) if isinstance(model, (str, os.PathLike)) else model
        context = name_structure(mip).signature()
    lib = Library(path)
    sid = lib.add(spec, origin=origin, note=note)
    lib.record(sid, calls=calls, finds=finds, gain_rel=gain_rel, seconds=seconds, context=context)
    lib.save()
    return sid


def run(model, x0, library=None, seconds=60.0, job_seconds=10.0, workers=4,
        incumbent_queue=None, on_improve=None, seed=0, learn=True, verbose=True):
    """
    LNS from ``x0`` over the library's arms on ``workers`` threads, each
    with its own single-threaded HiGHS (warm-started from the incumbent, as
    product LNS does), for ``seconds``. ``model`` is a ``MIP`` or a path
    (read with its column names). Each improvement goes to
    ``incumbent_queue.put`` and ``on_improve(value, x, arm_label)``.
    A job that ran on an older incumbent and improved it is replayed once on
    the newer one (merge). With ``learn`` the arms' results are written to
    the library at the end. Returns ``{"x", "objective", "arms"}`` (the
    model's own objective).
    """
    from jaddle import jaddle_mip as jm

    mip = jm.from_highs(model) if isinstance(model, (str, os.PathLike)) else model
    lib = library if isinstance(library, Library) else Library(library)
    structure = name_structure(mip)
    bandit = Bandit(lib.candidates(structure), prior=lib.prior_for(structure))
    if not bandit.arms:
        raise ValueError("the library has no spec that fits this model")
    decision = np.asarray(mip.integrality, bool)
    c = np.asarray(mip.c, np.float64)
    lock = threading.Lock()
    best = {"x": np.asarray(x0, np.float64).copy()}
    best["value"] = float(c @ best["x"])
    history = [best["x"]]
    replay = []  # (arm, free) to try on the next incumbent
    deadline = time.time() + float(seconds)
    stop = threading.Event()

    def worker(w):
        rng = np.random.default_rng(seed + 7919 * w)
        highs = jm._stop_on(jm._highs_submip(mip, decision), stop)
        while time.time() < deadline - 0.5 and not stop.is_set():
            with lock:
                center = best["x"].copy()
                before = best["value"]
                previous = history[-2] if len(history) > 1 else None
                if replay:
                    arm, free = replay.pop(0)
                else:
                    arm, free = bandit.pick(), None
            drawn = box(arm, structure, center, mip.lower, mip.upper, decision, rng,
                        previous=previous, free=free)
            if drawn is None:
                with lock:
                    arm.release(empty_draw=True)  # a draw that freed nothing still counts as a pull
                continue
            lo, hi, free = drawn
            budget = min(job_seconds, deadline - time.time())
            if budget <= 0.2:
                break
            started = time.time()
            x, proven = jm._product_job(highs, mip, center, lo, hi, budget)
            took = time.time() - started
            with lock:
                gain = 0.0
                if x is not None:
                    value = float(c @ x)
                    if value < best["value"] - 1e-9 * (1 + abs(best["value"])):
                        gain = relative_gain(best["value"], value)
                        if before > best["value"] + 1e-12:
                            # Found on an older point: replay the move on the new best.
                            replay.append((arm, free))
                        best["x"], best["value"] = x, value
                        history.append(x)
                        own = mip.objective(x) if hasattr(mip, "objective") else value
                        if verbose:
                            print(f"[lns] {own:.6f} by {arm.label} ({took:.1f}s, {free.size} free)", flush=True)
                        if incumbent_queue is not None:
                            incumbent_queue.put(x)
                        if on_improve is not None:
                            on_improve(own, x, arm.label)
                bandit.update(arm, gain, proven and gain == 0.0,
                              x is None and not proven and took >= budget * 0.95, took)

    threads = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(int(workers))]
    for t in threads:
        t.start()
    try:
        for t in threads:
            while t.is_alive():
                t.join(0.5)
    except KeyboardInterrupt:
        stop.set()
        for t in threads:
            t.join(5.0)
    stop.set()
    if learn:
        for a in bandit.arms:
            if a.calls:
                lib.record(a.id, calls=a.calls, finds=a.finds, gain_rel=a.gain,
                           seconds=a.seconds, context=structure.signature())
        lib.save()
    own = mip.objective(best["x"]) if hasattr(mip, "objective") else best["value"]
    return {"x": best["x"], "objective": own, "arms": bandit.stats()}
