"""Learned node selection (jaddle_nodesel): the policy library, the
bandit's epochs and rewards, the estimate picks' bookkeeping, and solves
with policies switching under them (they only reorder nodes, so the
optimum and the bounds must not change)."""

import heapq
import itertools
import json
import os
import sys

import numpy as np
import pytest

from jaddle import jaddle_lns as lns
from jaddle import jaddle_mip as jm
from jaddle import jaddle_nodesel as ns

sys.path.insert(0, os.path.dirname(__file__))
from test_mip import assert_solved, general_integer, reference, solve  # noqa: E402

# Root heuristics off, so the tree finds the incumbents and runs epochs.
_TREE = dict(
    cuts=False,
    fix_and_propagate=False,
    feasibility_pump=False,
    bulk_rounding=False,
    round_repair=False,
    probing=False,
)


def _spec(depth=2, gap=0.25, share=0.0, tie="estimate"):
    return {
        "kind": "nodesel",
        "plunge_depth": depth,
        "plunge_gap": gap,
        "estimate_share": share,
        "tie": tie,
    }


# ------------------------------------------------------------ library


def test_seed_policies_are_valid_and_distinct():
    lib = ns.NodePolicyLibrary(os.devnull + ".missing", seed=True)
    specs = lib.specs()
    assert len(specs) >= 6
    assert len({lns.spec_id(s) for s in specs}) == len(specs)
    for spec in specs:
        ns.validate_policy_spec(dict(spec))


@pytest.mark.parametrize(
    "bad",
    [
        {"kind": "window"},
        _spec(depth=-1),
        _spec(depth=2.5),
        _spec(gap=1.5),
        _spec(share=-0.1),
        _spec(tie="random"),
    ],
)
def test_rejects_bad_specs(bad):
    with pytest.raises(ValueError):
        ns.validate_policy_spec(dict(bad))


def test_spec_defaults_are_the_search_defaults():
    spec = ns.validate_policy_spec({"kind": "nodesel"})
    assert spec == _spec()


def test_library_round_trip_with_context(tmp_path):
    path = str(tmp_path / "policies.json")
    lib = ns.NodePolicyLibrary(path, seed=False)
    sid = lib.add(_spec(depth=4, share=0.25), origin="test")
    lib.record(sid, calls=10, finds=8, gain_rel=0.5, seconds=30.0, context="ctx")
    lib.save()
    again = ns.NodePolicyLibrary(path, seed=False)
    assert again.prior(sid, "ctx") > again.prior(sid, "other") > 0.5
    # The user's entry overrides the seed with the same id.
    seeded = ns.NodePolicyLibrary(path, seed=True)
    assert seeded.entries[sid]["stats"]["calls"] == 10


def test_bandit_decay_is_a_no_op_at_one():
    arms = [ns.PolicyArm(ns.validate_policy_spec(_spec(depth=d))) for d in (0, 2, 6)]
    bandit = lns.Bandit(arms, seed=0)
    for arm, gain in zip(arms, (0.1, 0.3, 0.0)):
        arm.pending = 1
        bandit.update(arm, gain, False, False, 2.0)
    before = bandit.scores().copy()
    bandit.decay(1.0)
    np.testing.assert_array_equal(bandit.scores(), before)
    bandit.decay(0.5)
    assert arms[0].calls == pytest.approx(0.5)
    assert arms[1].gain == pytest.approx(0.15)
    # Undecayed totals are what the library keeps.
    assert arms[1].total_calls == 1 and arms[1].total_gain == pytest.approx(0.3)


# ------------------------------------------------------------ epochs


def _policy(tmp_path, epoch=10.0, specs=None):
    lib = ns.NodePolicyLibrary(str(tmp_path / "p.json"), seed=False)
    for spec in specs or (_spec(depth=0), _spec(depth=6, share=0.25)):
        lib.add(spec)
    return ns.NodePolicy(lib, None, epoch=epoch, discount=0.9)


def test_epochs_reward_the_share_of_the_gap_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(ns, "MIN_EPOCH_NODES", 10)
    policy = _policy(tmp_path)
    spec = policy.tick(0.0, 0, lambda: 0.0, 10.0, paused=False)
    assert spec is not None and policy.applied == lns.spec_id(spec)
    first = policy.arm
    # Not due: too soon, then too few nodes.
    assert policy.tick(5.0, 100, lambda: 1.0, 10.0, paused=False) is None
    assert policy.tick(20.0, 5, lambda: 1.0, 10.0, paused=False) is None
    assert policy.epochs == 0
    policy.credit_primal(2.0)  # the tree's incumbent drop
    policy.tick(20.0, 100, lambda: 3.0, 8.0, paused=False)
    assert policy.epochs == 1
    # (drop 2 + rise 3) / gap 10, over 20 s.
    assert first.total_gain == pytest.approx(0.5)
    assert first.total_seconds == pytest.approx(20.0)
    assert policy.state["bound"] == 3.0 and policy.state["cutoff"] == 8.0


def test_pause_drops_the_open_epoch(tmp_path, monkeypatch):
    monkeypatch.setattr(ns, "MIN_EPOCH_NODES", 1)
    policy = _policy(tmp_path, epoch=1.0)
    policy.tick(0.0, 0, lambda: 0.0, 10.0, paused=False)
    assert policy.tick(0.5, 5, lambda: 1.0, 10.0, paused=True) is None
    assert policy.state is None and policy.abandoned == 1
    policy.tick(3.0, 10, lambda: 1.0, 10.0, paused=False)
    assert policy.paused_seconds == pytest.approx(2.5)
    assert policy.epochs == 0  # the epoch reopened at 3.0


def test_save_counts_wins_over_the_median(tmp_path, monkeypatch):
    monkeypatch.setattr(ns, "MIN_EPOCH_NODES", 1)
    policy = _policy(tmp_path, epoch=1.0)
    now, nodes, bound = 0.0, 0, 0.0
    policy.tick(now, nodes, lambda: bound, 100.0, paused=False)
    for _ in range(12):
        now, nodes = now + 1.0, nodes + 1
        # The deep arm closes ten times what the other does.
        bound += 5.0 if policy.arm.spec["plunge_depth"] == 6 else 0.5
        policy.tick(now, nodes, lambda: bound, 100.0, paused=False)
    policy.save()
    with open(tmp_path / "p.json") as fh:
        stats = {e["spec"]["plunge_depth"]: e["stats"] for e in json.load(fh)["specs"]}
    assert sum(s["calls"] for s in stats.values()) == policy.epochs == 12
    if 6 in stats and 0 in stats:
        assert stats[6]["finds"] / stats[6]["calls"] > stats[0]["finds"] / stats[0]["calls"]


def test_estimate_quota_carries_credit():
    picks, credit, total = 0, 0.0, 0
    for _ in range(8):
        picks, credit = ns.estimate_quota(0.25, 1, credit)
        total += picks
    assert total == 2
    picks, credit = ns.estimate_quota(0.125, 64, 0.0)
    assert picks == 8 and credit == pytest.approx(0.0)
    picks, credit = ns.estimate_quota(1.0, 0, 0.5)
    assert picks == 0 and credit == pytest.approx(0.5)


# ------------------------------------------------------------ estimate picks


class _Tree:
    """The parts of ``_BranchAndBound`` the estimate picks use."""

    take_estimate = jm._BranchAndBound.take_estimate
    return_estimate = jm._BranchAndBound.return_estimate
    key = jm._BranchAndBound.key
    next_node = jm._BranchAndBound.next_node
    estimate_on = jm._BranchAndBound.estimate_on

    def __init__(self, bounds, estimates):
        self.node_selection, self.node_tie = "hybrid", "estimate"
        self.incumbent, self.cutoff_from_start = (0.0, None), False
        self.memory_pressure = False
        self.plunge_node, self.plunge_depth, self.plunge_left = None, 2, 0
        self.batch_size = 1
        self.estimate_share, self.estimate_credit = 0.0, 0.0
        self.estimate_buffer, self.estimate_picks, self.in_transit = [], 0, []
        self.counter = itertools.count()
        self.open = []
        for bound, estimate in zip(bounds, estimates):
            node = jm._Node(bound, 0, None, None, None)
            node.estimate = estimate
            order = next(self.counter)
            heapq.heappush(self.open, (self.key(node, order), order, node))

    def cutoff(self):
        return 100.0

    def diving(self):
        return False

    def exact_plunges_on(self):
        return False


def test_take_estimate_keeps_every_node_counted():
    rng = np.random.default_rng(0)
    bounds = rng.uniform(0, 10, 40)
    estimates = bounds + rng.uniform(0, 20, 40)
    tree = _Tree(bounds, estimates)
    every = {id(e[2]) for e in tree.open}
    tree.take_estimate(5)
    assert len(tree.estimate_buffer) == 5 and len(tree.open) == 35
    held = {id(n) for n in tree.in_transit}
    assert held | {id(e[2]) for e in tree.open} == every
    taken = sorted(e[2].estimate for e in tree.estimate_buffer)
    assert taken == sorted(estimates)[:5]
    # Handed out lowest estimate first, without a second ``in_transit`` entry.
    first = tree.next_node()
    assert first.estimate == min(estimates) and len(tree.in_transit) == 5
    # The rest go back, rekeyed, and leave ``in_transit``.
    tree.return_estimate()
    assert len(tree.open) == 39 and tree.in_transit == [first]
    assert tree.estimate_picks == 1
    heap = list(tree.open)
    heapq.heapify(heap)
    assert [e[0] for e in heap] == [e[0] for e in tree.open]  # still a heap


def test_serial_estimate_share_interleaves_picks():
    bounds = np.arange(20, dtype=float)
    estimates = 100.0 - bounds  # the worst bound has the best estimate
    tree = _Tree(bounds, estimates)
    tree.estimate_share = 0.5
    taken = [tree.next_node().bound for _ in range(6)]
    assert taken == [0.0, 19.0, 1.0, 18.0, 2.0, 17.0]


def test_depth_tie_breaks_equal_bounds_by_depth():
    tree = _Tree([], [])
    shallow = jm._Node(1.0, 1, None, None, None)
    deep = jm._Node(1.0, 5, None, None, None)
    shallow.estimate, deep.estimate = 1.0, 9.0
    assert tree.key(shallow, 0) < tree.key(deep, 1)
    tree.node_tie = "depth"
    assert tree.key(deep, 1) < tree.key(shallow, 0)


# ------------------------------------------------------------ solves


@pytest.mark.parametrize("batch_size", [1, 8])
def test_solve_with_switching_policies(tmp_path, monkeypatch, batch_size):
    monkeypatch.setattr(ns, "MIN_EPOCH_NODES", 1)
    mip = general_integer(1, 14, 3, 10)
    path = str(tmp_path / "policies.json")
    result = solve(
        mip,
        batch_size=batch_size,
        node_policy=path,
        node_policy_epoch=1e-3,
        **_TREE,
    )
    assert_solved(result, mip, reference(mip))
    stats = result["node_policy"]
    assert stats["epochs"] > 0 and stats["active"] is not None
    assert sum(a["epochs"] for a in stats["arms"]) == stats["epochs"]
    # Learnt: the epochs went to the library, under the model's context.
    with open(path) as fh:
        saved = json.load(fh)["specs"]
    assert sum(e["stats"]["calls"] for e in saved) == stats["epochs"]


def test_solve_policy_off_by_default():
    mip = general_integer(1, 14, 3, 10)
    result = solve(mip, **_TREE)
    assert result["node_policy"] is None


def test_estimate_heavy_policy_keeps_the_optimum(tmp_path, monkeypatch):
    """Only the estimate-heavy policy: half the picks off the bound order,
    and the optimum and proven bound still hold."""
    monkeypatch.setattr(ns, "MIN_EPOCH_NODES", 1)
    lib = ns.NodePolicyLibrary(str(tmp_path / "p.json"), seed=False)
    lib.add(_spec(depth=4, share=0.5, tie="depth"))
    mip = general_integer(1, 14, 3, 10)
    for batch_size in (1, 8):
        result = solve(
            mip, batch_size=batch_size, node_policy=lib, node_policy_epoch=1e-3, **_TREE
        )
        assert_solved(result, mip, reference(mip))
        assert result["node_policy"]["estimate_picks"] > 0


def test_node_policy_needs_hybrid():
    with pytest.raises(ValueError, match="hybrid"):
        solve(general_integer(), node_selection="best_first", node_policy=True)
