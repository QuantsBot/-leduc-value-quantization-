"""One-output interventions and a paired revealed-rank control, seed 42."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .cfr import Tree
from .compare import neural_leaf, solve
from .public import encode, install_cut, DepthCFR
from .network import Predictor, load_model
from .quantization import quantize


def trace(t, pi):
    # P1 observes check-bet, holding one specific rank. Conditional best-response
    # values for all legal choices use optimal P1 continuation after the choice.
    _, response = t.best_response(pi, 0)
    br = pi.copy()
    for info, a in response.items():
        br[info] = 0
        br[info, a] = 1
    ev = t.values(br)
    reach = t.reach(pi)
    records = []
    for rank in range(3):
        bet_info = t.keys.index((1, rank, -1, 0, ((1,),)))
        info = t.keys.index((0, rank, -1, 0, ((1, 2),)))
        ids = np.flatnonzero(t.info == info)
        w = t.chance[ids]*reach[ids, 1]
        w /= w.sum()
        posterior = np.bincount([t.states[i].rank(t.states[i].cards[1]) for i in ids], weights=w, minlength=3)
        values = w @ ev[t.children[ids, :len(t.actions[info])], 0]
        assert np.isclose(posterior.sum(), 1) and np.isclose(values[0], -1)
        records.append(dict(rank="JQK"[rank], p2_bet_given_check=pi[bet_info, 1],
                            p2_ranks_given_p1_rank_check_bet=posterior.tolist(),
                            p1_fold_call_raise_ev=values.tolist()))
    return records


def hands(t, fixed):
    model = load_model("artifacts/models/value_network_fp32_seed42.pth")
    rows = []
    for label in ["none", "all"]+[f"P{p}{r}" for p in (1, 2) for r in "JQK"]:
        left, right = [neural_leaf(t, Predictor(quantize(model, b))) for b in ((16,16,8),(16,8,8))]
        def leaf(group, policy, reach):
            s = t.states[group[0][0]]
            y = left(group, policy, reach).copy()
            if label != "none" and s.rank(s.public)==2 and s.history[0]==(1,2,1):
                z = right(group, policy, reach)
                if label=="all":
                    return z
                i = 3*(int(label[1])-1)+"JQK".index(label[2])
                y[i] = z[i]
            return y
        pi, metrics, _ = solve(t, fixed, leaf, 100)
        upstream = {str(key):{str(action):float(pi[i,j]) for j,action in enumerate(t.actions[i])}
                    for i,key in enumerate(t.keys) if key[3]==0}
        rows.append(dict(label=label, metrics=metrics, trace=trace(t, pi), upstream=upstream))
    np.testing.assert_allclose([r["metrics"]["exploitability"] for r in rows[:2]],
                               [.7885832871904233,.5256408741724587],atol=1e-8)
    return rows


def paired_control(hidden, fixed):
    # A single shared conditional-payoff model. Hidden players never observe
    # pair-conditioned values: CFR aggregates them across the information set.
    install_cut(hidden, None)
    ids = hidden.cut_ids
    exact = hidden.values(fixed)[ids, 0]
    features = []
    for i in ids:
        s = hidden.states[i]
        pair = np.eye(3)[[s.rank(c) for c in s.cards]]
        features.append(encode(s, pair))
    x, unique = np.unique(features, axis=0, return_index=True)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = nn.Sequential(nn.Linear(25,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,1))
    inputs = torch.tensor(x)
    target = torch.tensor(exact[unique,None],dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(),lr=.003)
    for _ in range(1500):
        opt.zero_grad()
        nn.functional.mse_loss(model(inputs),target).backward()
        opt.step()
    models = {"oracle":exact}
    for bits in ((32,32,32),(16,16,8),(16,8,8)):
        models[str(bits)] = Predictor(quantize(model,bits))(np.stack(features)).ravel()
    rows = []
    for reveal in (False,True):
        t = Tree("leduc",reveal_ranks=reveal)
        continuation = fixed[hidden.info[t.representative]]
        install_cut(t,None)
        for label, prediction in models.items():
            # Split by BOTH ranks so the rank-CFV recursion preserves the
            # conditional payoff even when decisions depend on opponent rank.
            install_cut(t,None)
            groups = []
            for src,a,b in t.cut_groups:
                for pair in np.unique(3*a+b):
                    mask = (3*a+b)==pair
                    groups.append((src[mask],a[mask],b[mask]))
            t.cut_groups = groups
            pay = np.zeros(len(t.states))
            pay[ids] = prediction
            def leaf(group, policy, reach):
                nodes,a,b = group
                y = np.zeros(6)
                weighted = t.chance[nodes]*pay[nodes]
                y[a[0]] = weighted @ reach[nodes,1]
                y[3+b[0]] = -weighted @ reach[nodes,0]
                return y
            t.leaf_evaluator = leaf
            solver = DepthCFR(t,continuation)
            pi = solver.run(100)
            if label=="oracle":
                direct = Tree("leduc",reveal_ranks=reveal)
                direct.active_infos = t.active_infos.copy()
                reference = DepthCFR(direct,continuation)
                np.testing.assert_allclose(pi,reference.run(100),atol=1e-8)
            rows.append(dict(revealed=reveal,model=label,fit_mse=float(np.mean((prediction-exact)**2)),
                             **t.evaluate(pi)))
    return rows


if __name__=="__main__":
    t = Tree("leduc")
    fixed = np.load("results/baseline/leduc/strategy_10000.npz")["average_policy"]
    out = Path("results/hand_followup")
    out.mkdir(exist_ok=True)
    for name, run in [("hands",hands),("control",paired_control)]:
        data = run(t,fixed)
        (out/f"{name}.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
