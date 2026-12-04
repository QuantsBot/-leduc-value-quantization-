import numpy as np
import pytest
from leducq.cfr import Tree
from leducq.public import Continuation, cut_states, encode, install_cut, group_ranges


def test_card_constraints_and_zero_own_reach():
    full = Tree("leduc")
    s = cut_states(full)[0]
    continuation = Continuation(s, full, full.uniform())
    ranges = np.ones((2, 3))
    joint = continuation.joint_posterior(ranges)
    board = s.rank(s.public)
    assert joint[board, board] == 0  # only one card of board rank remains
    assert joint.sum() == pytest.approx(1)
    assert not np.allclose(joint, np.outer(joint.sum(axis=1), joint.sum(axis=0)))
    base = continuation.value(ranges)
    ranges[0, 0] = 0
    zero = continuation.value(ranges)
    assert zero[0] == pytest.approx(base[0])  # own reach excluded
    ranges[:] = 0
    assert np.allclose(continuation.value(ranges), 0)


def test_fixed_oracle_cut_and_full_search_have_identical_upstream_cfv():
    t = Tree("leduc")
    rng = np.random.default_rng(42)
    pi = rng.random(t.mask.shape) * t.mask
    pi /= pi.sum(axis=1, keepdims=True)
    direct = t.values(pi, "cfv")
    continuations = {s.public_key(): Continuation(s, t, pi) for s in cut_states(t)}
    def oracle(group, policy, reach):
        s = t.states[group[0][0]]
        return continuations[s.public_key()].value(group_ranges(t, group, reach))
    install_cut(t, oracle)
    cut = t.values(pi, "cfv")
    assert np.allclose(cut[0], direct[0], atol=1e-12)
    # A six-vector does not reconstruct values conditional on the hidden
    # opponent card. The invariant is aggregated information-set CFV/regret.
    for info, key in enumerate(t.keys):
        if key[3] != 0:
            continue
        ids = np.flatnonzero(t.info == info)
        p = key[0]
        assert cut[ids, p].sum() == pytest.approx(direct[ids, p].sum(), abs=1e-12)
        for a in range(len(t.actions[info])):
            children = t.children[ids, a]
            assert cut[children, p].sum() == pytest.approx(direct[children, p].sum(), abs=1e-12)
    for s in cut_states(t):
        assert encode(s, np.ones((2, 3))).shape == (25,)


def test_oracle_cfr_updates_match_direct_fixed_continuation():
    from leducq.public import DepthCFR
    from leducq.dataset import Teachers
    full, cut = Tree("leduc"), Tree("leduc")
    fixed = full.uniform()
    full.active_infos = np.array([k[3] == 0 for k in full.keys])
    teachers = Teachers(cut, fixed)
    install_cut(cut, teachers.oracle(cut))
    direct, oracle = DepthCFR(full, fixed), DepthCFR(cut, fixed)
    for _ in range(20):
        direct.step(); oracle.step()
        assert np.allclose(direct.regret, oracle.regret, atol=1e-11)
        assert np.allclose(direct.average_policy(), oracle.average_policy(), atol=1e-10)


def test_zero_boundary_reach_retains_counterfactual_continuation_average():
    from leducq.cfr import CFR
    t = Tree("leduc")
    continuation = Continuation(cut_states(t)[0], t, t.uniform())
    ranges = np.ones((2, 3)); ranges[0, 0] = 0
    continuation.set_ranges(ranges)
    solver = CFR(continuation.tree); solver.run(30)
    infos = np.array([key[0] == 0 and key[1] == 0 for key in continuation.tree.keys])
    assert np.all(solver.strategy_sum[infos].sum(axis=1) > 0)


def test_subgame_zero_reach_scalar_and_cfv_regrets_match():
    from leducq.cfr import CFR
    t = Tree("leduc")
    continuation = Continuation(cut_states(t)[0], t, t.uniform())
    continuation.set_ranges(np.array([[0, .2, .8], [.3, .1, .6]]))
    a, b = CFR(continuation.tree, "ev"), CFR(continuation.tree, "cfv")
    for _ in range(20):
        a.step(); b.step()
        assert np.allclose(a.last_delta, b.last_delta, atol=1e-12)
        assert np.allclose(a.average_policy(), b.average_policy(), atol=1e-10)
