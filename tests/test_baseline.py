from itertools import product
import numpy as np
import pytest
from leducq.games import initial_state, State, CALL, RAISE, FOLD
from leducq.cfr import Tree, CFR


@pytest.mark.parametrize("game", ["kuhn", "leduc"])
def test_full_tree_invariants(game):
    t = Tree(game)
    assert np.allclose(t.utilities.sum(axis=1), 0)
    assert np.allclose(t.uniform().sum(axis=1), 1)
    groups = {}
    for s in t.states:
        if s.player >= 0:
            key = s.info_key()
            assert s.legal_actions() == groups.setdefault(key, s.legal_actions())
    if game == "leduc":
        # A rank-based information set merges opponent cards AND own suit.
        assert len(t.keys) == 288
    for i in np.flatnonzero(t.player == -1):
        assert t.probs[i].sum() == pytest.approx(1)


def test_payoffs_and_leduc_rounds():
    s = State("leduc", cards=(0, 4), player=0)
    s = s.child(RAISE).child(RAISE)
    assert s.paid == (3, 5)
    assert s.legal_actions() == (FOLD, CALL)
    folded = s.child(FOLD)
    assert folded.returns() == (-3, 3)
    s = s.child(CALL)
    assert s.player == -1 and s.round == 1 and s.paid == (5, 5)
    assert all(c.public not in c.cards for c, _ in s.chance_outcomes())
    s = next(c for c, _ in s.chance_outcomes() if c.public == 1)
    s = s.child(CALL).child(CALL)
    assert s.returns() == (5, -5)  # pair J beats K
    tie = State("leduc", cards=(0, 1), public=4, player=-2, paid=(3, 3))
    assert tie.returns() == (0, 0)
    with pytest.raises(ValueError):
        initial_state("kuhn").child(CALL)


def test_information_does_not_expose_opponent():
    a = State("leduc", cards=(0, 2), public=4, round=1, player=0)
    b = State("leduc", cards=(1, 3), public=5, round=1, player=0)
    assert a.info_key() == b.info_key()


@pytest.mark.parametrize("game", ["kuhn", "leduc"])
def test_cfv_and_ev_recursions_and_regrets_agree(game):
    t = Tree(game)
    rng = np.random.default_rng(42)
    pi = rng.random(t.mask.shape) * t.mask
    pi /= pi.sum(axis=1, keepdims=True)
    r = t.reach(pi)
    ev, cf = t.values(pi, "ev", r), t.values(pi, "cfv", r)
    assert np.allclose(cf, ev * t.chance[:, None] * r[:, ::-1], atol=1e-12)
    scalar, weighted = CFR(t, "ev"), CFR(t, "cfv")
    for _ in range(15):
        scalar.step(); weighted.step()
        assert np.allclose(scalar.last_delta, weighted.last_delta, atol=1e-12)
        assert np.allclose(scalar.current_policy(), weighted.current_policy(), atol=1e-10)


def test_best_response_matches_all_pure_strategies():
    t = Tree("kuhn")
    rng = np.random.default_rng(17)
    pi = rng.random(t.mask.shape) * t.mask
    pi /= pi.sum(axis=1, keepdims=True)
    for p in (0, 1):
        infos = [i for i, k in enumerate(t.keys) if k[0] == p]
        values = []
        for choices in product(*[range(len(t.actions[i])) for i in infos]):
            profile = pi.copy()
            for info, a in zip(infos, choices):
                profile[info] = 0; profile[info, a] = 1
            values.append(t.values(profile)[0, p])
        best, chosen = t.best_response(pi, p)
        assert best == pytest.approx(max(values), abs=1e-12)
        assert len(chosen) == len(infos)


def test_kuhn_convergence():
    t = Tree("kuhn")
    c = CFR(t)
    initial = t.evaluate(t.uniform())["exploitability"]
    result = t.evaluate(c.run(3000))
    assert result["expected_value_p1"] == pytest.approx(-1/18, abs=.005)
    assert result["exploitability"] < .02
    assert result["exploitability"] < initial
    assert (c.regret < 0).any()
