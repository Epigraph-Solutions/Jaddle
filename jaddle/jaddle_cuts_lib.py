"""
Learned cut library: structure-driven aggregation templates, chosen by a
contextual bandit and kept across runs (the cut-side twin of
``jaddle_lns``).

A learned neighbourhood can only waste time; a wrong cut cuts off the
optimum. So the library never learns cuts. It learns *where to look*:
which rows of the model to add up, given its index structure, before
Jaddle's own separators (c-MIR, lifted covers) run on the sum. A sum of
``<=`` rows with weight one (and of equalities, either sign) holds at every
feasible point, and those separators are valid for any valid row over
bounds that hold at every node (the root box), so every cut is valid by
construction. The ``induced_cover`` kind adds a precedence-constrained
knapsack cover, proved in its docstring.

Template kinds (``spec["kind"]``):

* ``window_sum``: rows of one row class (``RowIndex``) that share every
  constant index but the time-like one (``jaddle_lns.time_dimension``),
  summed over a window of ``width_frac`` of its periods: multi-period
  capacities and stock balances, whose sums give (l,S)-like MIR cuts.
* ``index_sum``: rows of one class sharing a value of a constant index
  (``dim_rank``) summed: all of one crew's, one block's or one store's.
* ``induced_cover``: knapsack rows ``Σ w_j x_j <= b`` over binaries, with
  the implications ``x_i <= x_j`` of two-entry precedence rows: a set
  ``S`` whose items with everything they imply (to ``depth`` steps) weigh
  more than ``b`` gives ``Σ_S x_i <= |S| − 1``.

``CutLibrary`` is ``jaddle_lns.Library`` with its own seed
(``jaddle/data/cuts_seed.json``) and file (``~/.jaddle/cut_library.json``,
``JADDLE_CUT_LIBRARY``); stats are kept per structure context, as for LNS.
The bandit is ``jaddle_lns.Bandit``, rewarded with the root bound's
relative rise per second, shared out by the cuts' duals.
"""

import os

import numpy as np
import scipy.sparse as sp

from jaddle import jaddle_lns as lns

CUT_KINDS = ("window_sum", "index_sum", "induced_cover")
_CUT_SEED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "cuts_seed.json")
# Rows summed into one aggregate at most; groups drawn a template call.
_MAX_ROWS_SUMMED = 200
_DEFAULT_GROUPS = 16
# Row classes a spec is bound to at most (largest first).
_CLASSES_PER_SPEC = 3
# A sum longer than this is not separated (c-MIR's cost grows with it).
_MAX_AGGREGATE_NNZ = 5000


def default_cut_path():
    return os.environ.get("JADDLE_CUT_LIBRARY") or os.path.join(
        os.path.expanduser("~"), ".jaddle", "cut_library.json"
    )


def validate_cut_spec(spec):
    kind = spec.get("kind")
    if kind not in CUT_KINDS:
        raise ValueError(f"cut template kind {kind!r} not one of {CUT_KINDS}")
    return spec


# ---------------------------------------------------------------- rows


class RowIndex:
    """The model's rows sorted into classes for the templates. A row's
    family is the index family (``jaddle_lns.Structure``) holding most of
    its entries; its key is, per index dimension of that family, the
    value every one of its family columns shares (``-1``: they differ).
    A class is the rows with one family, one set of constant dimensions
    and one sense (equality or ``<=``)."""

    def __init__(self, mip, structure, rows=None):
        A = mip.A.tocsr()
        m = A.shape[0] if rows is None else int(rows)
        self.A = A[:m]
        self.b = np.asarray(mip.b, np.float64)[:m]
        self.n_eq = int(mip.n_eq)
        self.n = int(mip.num_variables)
        self.structure = structure
        fam_of = np.full(self.n, -1, np.int64)
        pos_of = np.full(self.n, -1, np.int64)
        for k, f in enumerate(structure.families):
            fam_of[f.cols] = k
            pos_of[f.cols] = np.arange(len(f.cols))
        classes = {}
        A = self.A
        for r in range(m):
            cols = A.indices[A.indptr[r]:A.indptr[r + 1]]
            if cols.size == 0:
                continue
            fams = fam_of[cols]
            fams = fams[fams >= 0]
            if fams.size == 0:
                continue
            k = int(np.bincount(fams).argmax())
            f = structure.families[k]
            idx = f.idx[pos_of[cols[fam_of[cols] == k]]]
            const = np.all(idx == idx[0], axis=0)
            key = np.where(const, idx[0], -1)
            cls = (k, tuple(bool(c) for c in const), r < self.n_eq)
            entry = classes.setdefault(cls, ([], []))
            entry[0].append(r)
            entry[1].append(key)
        self.classes = {
            cls: (np.asarray(rs, np.int64), np.asarray(keys, np.int64).reshape(len(rs), -1))
            for cls, (rs, keys) in classes.items()
        }

    def family(self, cls):
        return self.structure.families[cls[0]]

    def aggregate(self, rows, sign=1.0):
        """``sign`` times the sum of ``rows`` as ``(idx, a, b)``, a row
        ``a · x[idx] <= b``. ``sign = -1`` only for equalities."""
        rows = np.asarray(rows, np.int64)[:_MAX_ROWS_SUMMED]
        if sign < 0:
            assert np.all(rows < self.n_eq), "only equalities may be negated"
        sub = self.A[rows]
        summed = sp.csr_matrix(sub.sum(axis=0))
        summed.eliminate_zeros()
        idx = summed.indices.astype(np.int64)
        a = sign * summed.data.astype(np.float64)
        keep = np.abs(a) > 1e-12
        return idx[keep], a[keep], float(sign * self.b[rows].sum())


# ---------------------------------------------------------------- arms


class CutArm(lns.Arm):
    """A template bound to one row class (``None`` for ``induced_cover``)."""

    def __init__(self, spec, cls, index):
        super().__init__(spec, None if cls is None else index.family(cls), index.structure)
        self.cls = cls
        self.index = index
        self.produced = 0  # violated cuts found, over the run

    @property
    def label(self):
        s = self.spec
        parts = [s["kind"]]
        if self.cls is not None:
            f = self.index.family(self.cls)
            const = "".join("c" if c else "v" for c in self.cls[1])
            parts.append(f"{f.name}[{const}]{'=' if self.cls[2] else '<='}")
        for key in ("width_frac", "dim_rank", "depth", "groups"):
            if key in s:
                parts.append(f"{key}={s[key]}")
        return " ".join(map(str, parts)) + f" x{self.scale:.2f}"

    def groups(self):
        return max(1, int(round(self.spec.get("groups", _DEFAULT_GROUPS) * min(self.scale, 4.0))))

    def aggregates(self, rng):
        """The rows to separate from: a list of ``(idx, a, b)``."""
        kind = self.spec["kind"]
        rows, keys = self.index.classes[self.cls]
        f = self.index.family(self.cls)
        out = []
        if kind == "window_sum":
            d = self.structure.time[f.name][0]
            others = [e for e in range(keys.shape[1]) if e != d]
            group_key = keys[:, others] if others else np.zeros((len(rows), 1), np.int64)
            uniq, group_of = np.unique(group_key, axis=0, return_inverse=True)
            group_of = np.asarray(group_of).reshape(-1)
            picks = rng.choice(len(uniq), size=min(self.groups(), len(uniq)), replace=False)
            for g in picks:
                mine = np.flatnonzero(group_of == g)
                times = np.unique(keys[mine, d])
                if times.size < 2:
                    continue
                w = lns._size(self.spec.get("width_frac", 0.2), self.spec.get("width"),
                              times.size, self.scale)
                w = max(2, min(w, times.size))
                start = int(rng.integers(0, times.size - w + 1))
                window = times[start:start + w]
                chosen = rows[mine[np.isin(keys[mine, d], window)]]
                out += self._signed(chosen)
        else:  # index_sum
            d = f.dim_by_rank(self.spec.get("dim_rank", 0))
            values = np.unique(keys[:, d])
            picks = rng.choice(values, size=min(self.groups(), values.size), replace=False)
            for v in picks:
                chosen = rows[keys[:, d] == v]
                if chosen.size >= 2:
                    out += self._signed(chosen)
        return [row for row in out if row[0].size and row[0].size <= _MAX_AGGREGATE_NNZ]

    def _signed(self, chosen):
        rows = [self.index.aggregate(chosen)]
        if self.cls[2]:  # equalities: the other sign too
            rows.append(self.index.aggregate(chosen, -1.0))
        return rows


# ---------------------------------------------------------------- induced covers


class Precedence:
    """Implications ``x_i = 1 ⇒ x_j = 1`` from two-entry rows over binaries
    ``a·x_i − a·x_j <= 0`` (``a > 0``; an equality gives both ways), and
    the knapsack rows ``Σ w_j x_j <= b`` (``w > 0``, binaries, ``b > 0``,
    at least three entries)."""

    def __init__(self, mip, lower, upper, rows=None):
        A = mip.A.tocsr()
        m = A.shape[0] if rows is None else int(rows)
        b = np.asarray(mip.b, np.float64)
        n_eq = int(mip.n_eq)
        binary = np.asarray(mip.integrality, bool) & (lower >= 0) & (upper <= 1)
        heads, tails, knap = [], [], []
        for r in range(m):
            lo, hi = A.indptr[r], A.indptr[r + 1]
            cols, vals = A.indices[lo:hi], A.data[lo:hi]
            if hi - lo == 2 and abs(b[r]) < 1e-12 and vals[0] * vals[1] < 0 \
                    and abs(vals[0] + vals[1]) <= 1e-9 * abs(vals[0]) and binary[cols].all():
                i, j = (cols[0], cols[1]) if vals[0] > 0 else (cols[1], cols[0])
                heads.append(i)
                tails.append(j)  # x_i <= x_j
                if r < n_eq:
                    heads.append(j)
                    tails.append(i)
            elif r >= n_eq and hi - lo >= 3 and b[r] > 0 and np.all(vals > 0) and binary[cols].all():
                knap.append(r)
        self.n = A.shape[1]
        self.succ = sp.csr_matrix(
            (np.ones(len(heads)), (np.asarray(heads, np.int64), np.asarray(tails, np.int64))),
            shape=(self.n, self.n),
        )
        self.knapsacks = np.asarray(knap, np.int64)
        self.A, self.b = A, b

    def usable(self):
        return self.succ.nnz > 0 and self.knapsacks.size > 0

    def closure(self, i, depth):
        seen = {int(i)}
        frontier = [int(i)]
        succ = self.succ
        for _ in range(depth):
            nxt = []
            for u in frontier:
                for v in succ.indices[succ.indptr[u]:succ.indptr[u + 1]]:
                    if v not in seen:
                        seen.add(int(v))
                        nxt.append(int(v))
            if not nxt:
                break
            frontier = nxt
        return seen

    def cuts(self, x, rng, rows, depth):
        """Induced covers from the knapsack rows ``rows`` at ``x``.

        Validity: let ``S`` be items of the row and ``C(S)`` everything they
        imply (within ``depth`` steps, a subset of the full implication
        closure). At a feasible point with ``x_i = 1`` for all ``i`` in
        ``S``, every item of ``C(S)`` is 1, so the row's left side is at
        least ``w(C(S) ∩ row)`` (weights are positive, other items >= 0).
        If that exceeds ``b`` no feasible point has all of ``S`` at 1, so
        ``Σ_S x_i <= |S| − 1`` holds at every feasible point."""
        out = []
        A, b = self.A, self.b
        for r in rows:
            lo, hi = A.indptr[r], A.indptr[r + 1]
            cols, w = A.indices[lo:hi], A.data[lo:hi]
            weight = dict(zip(cols.tolist(), w.tolist()))
            cand = [int(c) for c in cols if x[c] > 1e-6]
            if not cand:
                continue
            closures = {c: self.closure(c, depth) for c in cand}
            cweight = {c: sum(weight.get(v, 0.0) for v in closures[c]) for c in cand}
            cand.sort(key=lambda c: (1.0 - x[c]) / max(cweight[c], 1e-12))
            S, covered = [], set()
            for c in cand:
                S.append(c)
                covered |= closures[c]
                if sum(weight.get(v, 0.0) for v in covered) > b[r] + 1e-9 * (1 + abs(b[r])):
                    break
            else:
                continue
            # Minimal: drop items (largest x first is kept) while still a cover.
            for c in sorted(S, key=lambda c: x[c]):
                if len(S) <= 1:
                    break
                rest = [s for s in S if s != c]
                union = set().union(*(closures[s] for s in rest))
                if sum(weight.get(v, 0.0) for v in union) > b[r] + 1e-9 * (1 + abs(b[r])):
                    S = rest
            if sum(x[s] for s in S) > len(S) - 1 + 1e-6:
                idx = np.asarray(sorted(S), np.int64)
                out.append((idx, np.ones(idx.size), float(len(S) - 1)))
        return out


# ---------------------------------------------------------------- library


class CutLibrary(lns.Library):
    SEED_PATH = _CUT_SEED

    @staticmethod
    def default_path():
        return default_cut_path()

    @staticmethod
    def validate_spec(spec):
        return validate_cut_spec(spec)

    def candidates(self, index, precedence=None):
        """The arms of every template on ``index`` (a ``RowIndex``)."""
        st = index.structure
        arms = []
        by_size = sorted(index.classes, key=lambda c: -len(index.classes[c][0]))
        for e in self.entries.values():
            spec = e["spec"]
            kind = spec["kind"]
            if kind == "induced_cover":
                if precedence is not None and precedence.usable():
                    arms.append(CutArm(spec, None, index))
                continue
            fits = []
            for cls in by_size:
                rows, keys = index.classes[cls]
                if rows.size < 2:
                    continue
                f = index.family(cls)
                if kind == "window_sum":
                    t = st.time.get(f.name)
                    if t is None or not cls[1][t[0]] or np.unique(keys[:, t[0]]).size < 2:
                        continue
                else:
                    d = f.dim_by_rank(spec.get("dim_rank", 0))
                    if not cls[1][d] or np.unique(keys[:, d]).size >= rows.size:
                        continue  # one row a value: nothing to add up
                fits.append(cls)
            for cls in fits[:_CLASSES_PER_SPEC]:
                arms.append(CutArm(spec, cls, index))
        return arms


class CutTemplates:
    """The search's side of the cut library: the row index, implications,
    arms and bandit for one MIP's columns, and the separation of a sample
    of templates at a point (``separate``). ``separate`` is safe on a
    worker thread under the caller's lock."""

    def __init__(self, mip, names, library, lower, upper, k=3):
        from jaddle import jaddle_mip as jm

        self.jm = jm
        self.library = library if isinstance(library, CutLibrary) else CutLibrary(
            None if library is True else library
        )
        self.structure = lns.name_structure(mip, names=names)
        self.index = RowIndex(mip, self.structure)
        self.precedence = Precedence(mip, np.asarray(lower), np.asarray(upper))
        self.n = int(mip.num_variables)
        self.is_int = np.asarray(mip.integrality, bool)
        self.k = int(k)
        self.bandit = lns.Bandit(
            self.library.candidates(self.index, self.precedence),
            prior=self.library.prior_for(self.structure),
        )
        self.by_family = {f"lib:{a.id}:{i}": a for i, a in enumerate(self.bandit.arms)}
        self.family_of = {id(a): fam for fam, a in self.by_family.items()}
        self.round = {}  # arm id -> [seconds, produced] for the last round

    def active(self):
        return bool(self.bandit.arms)

    def separate(self, x, lower, upper, learn=True):
        """Cuts ``(family, idx, coef, rhs)`` from ``k`` templates sampled
        without replacement. With ``learn`` the round's per-arm seconds
        and counts are kept for ``credit``; otherwise the picks are
        released (tree rounds)."""
        import time

        jm = self.jm
        x = np.asarray(x, np.float64)
        if x.size != self.n:
            return []
        lower, upper = np.asarray(lower, np.float64), np.asarray(upper, np.float64)
        binary = self.is_int & (lower >= 0) & (upper <= 1)
        cuts = []
        self.round = {}
        for arm in self.bandit.sample(self.k):
            started = time.time()
            family = self.family_of[id(arm)]
            found = []
            try:
                if arm.spec["kind"] == "induced_cover":
                    knap = self.precedence.knapsacks
                    take = min(arm.groups() * 4, knap.size)
                    rows = self.bandit.rng.choice(knap, size=take, replace=False)
                    found = self.precedence.cuts(x, self.bandit.rng, rows, int(arm.spec.get("depth", 3)))
                else:
                    for idx, a, b in arm.aggregates(self.bandit.rng):
                        cut = jm.cmir_cut(idx, a, b, x, lower, upper, self.is_int)
                        if cut is not None:
                            found.append(cut)
                        found += jm.cover_cuts(idx, a, b, x, lower, upper, binary)
            except Exception:
                found = []
            found = [(family, *c) for c in found]
            found = jm.violated_cuts(found, x)
            seconds = time.time() - started
            arm.produced += len(found)
            if learn:
                self.round[id(arm)] = [arm, seconds, len(found)]
            else:
                arm.release()
            cuts += found
        return cuts

    def credit(self, gain_rel, cut_families, cut_duals):
        """After a round's re-solve: share the bound's relative rise
        ``gain_rel`` among this round's arms by the dual weight of their
        cuts in the LP (``cut_families``, ``cut_duals`` aligned), and update
        the bandit. An arm with no violated cut grows its groups."""
        weight = {}
        total = 0.0
        for fam, dual in zip(cut_families, cut_duals):
            v = abs(float(dual))
            total += v
            if isinstance(fam, str) and fam in self.by_family:
                arm = self.by_family[fam]
                weight[id(arm)] = weight.get(id(arm), 0.0) + v
        for key, (arm, seconds, produced) in self.round.items():
            share = weight.get(key, 0.0) / total if total > 0 else 0.0
            gain = max(0.0, gain_rel) * share
            self.bandit.update(arm, gain, produced == 0, False, seconds)
        self.round = {}

    def release_round(self):
        for arm, _, _ in self.round.values():
            arm.release()
        self.round = {}

    def stats(self):
        return {
            "arms": [dict(s, produced=a.produced) for s, a in
                     zip(self.bandit.stats(), sorted(self.bandit.arms, key=lambda a: -a.gain))],
            "context": self.structure.signature(),
            "features": self.structure.features(),
        }

    def save(self):
        context = self.structure.signature()
        for a in self.bandit.arms:
            if a.calls:
                self.library.record(a.id, calls=a.calls, finds=a.finds, gain_rel=a.gain,
                                    seconds=a.seconds, context=context)
        self.library.save()


def save_template(spec, origin=None, note=None, gain_rel=0.0, calls=0, finds=0,
                  seconds=0.0, path=None, model=None):
    """Add a cut template to the user's cut library (``path``), with what it
    achieved, filed under ``model``'s structure context when given."""
    context = None
    if model is not None:
        from jaddle import jaddle_mip as jm

        mip = jm.from_highs(model) if isinstance(model, (str, os.PathLike)) else model
        context = lns.name_structure(mip).signature()
    lib = CutLibrary(path)
    sid = lib.add(spec, origin=origin, note=note)
    lib.record(sid, calls=calls, finds=finds, gain_rel=gain_rel, seconds=seconds, context=context)
    lib.save()
    return sid
