"""
Learned node selection: a contextual bandit over node-selection policies,
kept across runs (the node-selection twin of ``jaddle_lns`` and
``jaddle_cuts_lib``).

The order nodes are taken in never changes which nodes must be solved to
raise the bound past a level, with the incumbent fixed: every node below it
has to be, whatever the order. Order pays through incumbents found sooner
(more pruning) and through how plunges and batch slots are shared between
those and the best-bound nodes. So the bandit does not rank nodes; it
picks, every epoch of the tree, a *policy*: how deep plunges go
(``plunge_depth``) and how far above the best bound they may stray
(``plunge_gap``), the share of node picks taken by lowest estimate of the
node's best solution instead of lowest bound (``estimate_share``, SCIP's
best-estimate interleaving), and the second key among equal bounds
(``tie``). Policies only reorder open nodes, so bounds and pruning are
exact under every one.

An epoch's reward is the share of the gap at its start that the tree closed
in it, per second: the rise of the tree's own open bound
(``_BranchAndBound.open_bound``) plus the drops of the incumbent by points
the tree found (``TREE_SOURCES``), not HiGHS's, the LNS lanes' or the
user's. The tree changes as it goes (early epochs pay through incumbents,
late ones through the bound), so the bandit's counts decay by ``discount``
each epoch (discounted UCB).

``NodePolicyLibrary`` is ``jaddle_lns.Library`` with its own seed
(``jaddle/data/nodesel_seed.json``) and file
(``~/.jaddle/node_policy_library.json``, ``JADDLE_NODE_POLICY_LIBRARY``);
stats are kept per structure context (``jaddle_lns.Structure.signature``),
an epoch counting as a find when its rate beat the run's median, so the
prior across runs is each policy's win rate on that kind of model.
"""

import math
import os

import numpy as np

from jaddle import jaddle_lns as lns

POLICY_KIND = "nodesel"
TIES = ("estimate", "depth")
_NODESEL_SEED = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "nodesel_seed.json"
)
# The marks (``_LOG_SOURCES``) of incumbents the tree's own nodes gave:
# node LPs and the heuristics run from node points. Their drops are an
# epoch's primal reward; the other lanes' (HiGHS, LNS, the user's) are not.
TREE_SOURCES = frozenset("TDHBENGUPFOCRI")
# An epoch closes after ``epoch`` seconds and at least this many nodes.
MIN_EPOCH_NODES = 50


def default_policy_path():
    return os.environ.get("JADDLE_NODE_POLICY_LIBRARY") or os.path.join(
        os.path.expanduser("~"), ".jaddle", "node_policy_library.json"
    )


def validate_policy_spec(spec):
    """Check a policy spec and fill its defaults (the search's own:
    ``plunge_depth`` 2, ``plunge_gap`` 0.25, no estimate picks, ties by
    estimate). Raises ``ValueError``."""
    kind = spec.get("kind")
    if kind != POLICY_KIND:
        raise ValueError(f"node policy kind {kind!r} is not {POLICY_KIND!r}")
    spec.setdefault("plunge_depth", 2)
    spec.setdefault("plunge_gap", 0.25)
    spec.setdefault("estimate_share", 0.0)
    spec.setdefault("tie", "estimate")
    depth = spec["plunge_depth"]
    if not (isinstance(depth, int) and 0 <= depth <= 64):
        raise ValueError(f"plunge_depth must be an int in [0, 64], not {depth!r}")
    if not 0.0 <= float(spec["plunge_gap"]) <= 1.0:
        raise ValueError(f"plunge_gap must be in [0, 1], not {spec['plunge_gap']!r}")
    if not 0.0 <= float(spec["estimate_share"]) <= 1.0:
        raise ValueError(
            f"estimate_share must be in [0, 1], not {spec['estimate_share']!r}"
        )
    if spec["tie"] not in TIES:
        raise ValueError(f"tie must be one of {TIES}, not {spec['tie']!r}")
    return spec


class NodePolicyLibrary(lns.Library):
    """The seed policies and the user's own, as ``jaddle_lns.Library``."""

    SEED_PATH = _NODESEL_SEED

    @staticmethod
    def default_path():
        return default_policy_path()

    @staticmethod
    def validate_spec(spec):
        return validate_policy_spec(spec)

    def candidates(self, structure=None):
        return [PolicyArm(e["spec"]) for e in self.entries.values()]


class PolicyArm:
    """A policy spec with its counts, as ``jaddle_lns.Bandit`` reads them
    (``id``, ``calls``, ``gain``, ``seconds``, ``pending``). ``calls``,
    ``gain`` and ``seconds`` decay (``Bandit.decay``); the ``total_``
    counts do not, and are what the library keeps."""

    def __init__(self, spec):
        self.spec = spec
        self.id = lns.spec_id(spec)
        self.calls = 0
        self.finds = 0
        self.pending = 0
        self.gain = 0.0
        self.seconds = 0.0
        self.total_calls = 0
        self.total_gain = 0.0
        self.total_seconds = 0.0

    @property
    def label(self):
        s = self.spec
        return (
            f"depth={s['plunge_depth']} gap={s['plunge_gap']:g} "
            f"est={s['estimate_share']:g} tie={s['tie']}"
        )

    def record(self, gain_rel, proven, timed_out, seconds):
        self.pending = max(0, self.pending - 1)
        self.calls += 1
        self.seconds += float(seconds)
        self.total_calls += 1
        self.total_seconds += float(seconds)
        if gain_rel > 0:
            self.finds += 1
            self.gain += float(gain_rel)
            self.total_gain += float(gain_rel)

    def stats(self):
        return {
            "id": self.id,
            "label": self.label,
            "epochs": self.total_calls,
            "gain_rel": self.total_gain,
            "seconds": round(self.total_seconds, 3),
            "rate": self.total_gain / self.total_seconds if self.total_seconds else 0.0,
        }


class NodePolicy:
    """The bandit and its epochs, for ``_BranchAndBound``: ``tick`` once a
    loop step; it returns a policy spec to apply when the active one
    changes. ``credit_primal`` adds an incumbent drop by the tree.

    ``structure``: the model's ``jaddle_lns.Structure`` (its signature is
    the library context; ``None``: global stats only). ``epoch``: seconds
    an epoch lasts at least (also ``MIN_EPOCH_NODES`` nodes).
    ``discount``: the factor the counts decay by each epoch. ``learn``:
    whether ``save`` writes the run's stats to the library."""

    def __init__(
        self, library, structure=None, epoch=30.0, discount=0.9, learn=True, seed=0
    ):
        if not epoch > 0:
            raise ValueError(f"node_policy_epoch must be positive, not {epoch!r}")
        if not 0.0 < discount <= 1.0:
            raise ValueError(f"node_policy_discount must be in (0, 1], not {discount!r}")
        self.library = library
        self.structure = structure
        self.context = None
        if structure is not None:
            try:
                self.context = structure.signature()
            except Exception:  # an odd structure: global stats only
                self.context = None
        self.epoch = float(epoch)
        self.discount = float(discount)
        self.learn = bool(learn)
        self.bandit = lns.Bandit(
            library.candidates(structure),
            prior=lambda sid: library.prior(sid, self.context),
            seed=seed,
        )
        self.arm = None  # the active arm
        self.applied = None  # the id of the policy the search runs
        self.state = None  # the open epoch
        self.epochs = 0
        self.switches = 0
        self.abandoned = 0
        self.paused_seconds = 0.0
        self.paused_at = None
        self.rates = []  # (arm id, rate) of each epoch, for ``save``
        self.saved = False

    def credit_primal(self, drop):
        """An incumbent drop (min form) by a point the tree found."""
        if self.state is not None and drop > 0:
            self.state["drop"] += float(drop)

    def tick(self, now, nodes, bound_fn, cutoff, paused):
        """One step of the epochs at wall time ``now`` with ``nodes`` solved:
        close the open epoch when due (its reward from ``bound_fn()``, the
        tree's open bound, and the cutoff then), pick the next arm and open
        the next epoch. ``paused``: the policy has no effect now (no
        incumbent, memory pressure, the tree parked); an open epoch is
        dropped unrewarded. Returns the spec to apply, or ``None``."""
        if paused:
            if self.paused_at is None:
                self.paused_at = now
            if self.state is not None:
                self.state = None
                self.abandoned += 1
            return None
        if self.paused_at is not None:
            self.paused_seconds += now - self.paused_at
            self.paused_at = None
        state = self.state
        if state is not None:
            if now - state["start"] < self.epoch or nodes - state["nodes"] < MIN_EPOCH_NODES:
                return None
            bound = bound_fn()
            self.close_epoch(state, now, bound, cutoff)
            self.bandit.decay(self.discount)
            self.pick()
        else:
            bound = bound_fn()
            if self.arm is None:
                self.pick()
        self.state = dict(
            start=now, nodes=nodes, bound=bound, cutoff=cutoff, drop=0.0, arm=self.arm
        )
        if self.arm.id != self.applied:
            self.switches += self.applied is not None
            self.applied = self.arm.id
            return self.arm.spec
        return None

    def pick(self):
        arm = self.bandit.pick()
        arm.pending = 0  # one slot: the arm stays drawable next epoch
        self.arm = arm

    def close_epoch(self, state, now, bound, cutoff):
        seconds = max(now - state["start"], 1e-6)
        gap = state["cutoff"] - state["bound"]
        if not (np.isfinite(gap) and gap > 0):
            self.abandoned += 1
            return
        top = min(bound, cutoff) if np.isfinite(cutoff) else bound
        rise = max(top - state["bound"], 0.0) if np.isfinite(top) else gap
        gain = min(max((state["drop"] + rise) / gap, 0.0), 1.0)
        arm = state["arm"]
        arm.pending = 1  # ``record`` releases it
        self.bandit.update(arm, gain, False, False, seconds)
        self.rates.append((arm.id, gain / seconds))
        self.epochs += 1

    def stats(self):
        return {
            "active": None if self.arm is None else self.arm.label,
            "epochs": self.epochs,
            "switches": self.switches,
            "abandoned": self.abandoned,
            "paused_seconds": round(self.paused_seconds, 3),
            "context": self.context,
            "arms": [
                a.stats()
                for a in sorted(self.bandit.arms, key=lambda a: -a.total_gain)
            ],
        }

    def save(self):
        """Add the run's epochs to the library (an epoch whose rate beat the
        run's median counts as a find) and write it, once."""
        if self.saved or not self.learn:
            return
        self.saved = True
        if not self.rates:
            return
        median = float(np.median([rate for _, rate in self.rates]))
        wins = {}
        for sid, rate in self.rates:
            wins[sid] = wins.get(sid, 0) + (rate > median)
        for arm in self.bandit.arms:
            if not arm.total_calls:
                continue
            self.library.record(
                arm.id,
                calls=arm.total_calls,
                finds=wins.get(arm.id, 0),
                gain_rel=arm.total_gain,
                seconds=arm.total_seconds,
                context=self.context,
            )
        self.library.save()


def estimate_quota(share, slots, credit):
    """Picks by lowest estimate among the next ``slots`` node picks: the
    credit ``share * slots`` added to ``credit`` (what earlier calls left
    over), rounded down. Returns ``(picks, credit left)``; a serial search
    (``slots`` 1) takes one every ``1 / share`` picks."""
    credit += float(share) * slots
    picks = min(int(math.floor(credit + 1e-9)), slots)
    return picks, max(credit - picks, 0.0)
