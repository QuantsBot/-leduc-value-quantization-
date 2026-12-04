"""Audit every attainable budget and intervene on one public state at a time."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cfr import Tree
from .compare import select, neural_leaf, solve
from .network import load_model, Predictor
from .public import cut_states
from .quantization import quantize


def main():
    root = Path("results/quantization_fixed")
    out = Path("results/budget_followup")
    out.mkdir(exist_ok=True)
    audit = []
    for path in sorted(root.glob("seed*/candidates.csv")):
        rows = pd.read_csv(path).to_dict("records")
        assert len({r["bits"] for r in rows}) == len(rows) == 64
        for budget in sorted({r["packed_payload_bytes"] for r in rows}):
            left, right = [select(rows, budget, objective)
                           for objective in ("validation_mse", "exploitability")]
            audit.append(dict(seed=int(path.parent.name[4:]), budget=budget,
                              feasible=sum(r["packed_payload_bytes"] <= budget for r in rows),
                              mse_bits=left["bits"], strategy_bits=right["bits"],
                              gap=left["exploitability"]-right["exploitability"]))
    frame = pd.DataFrame(audit)
    frame.to_csv(out / "budgets.csv", index=False)
    print(frame[frame.budget.isin([6655, 12735])].to_string(index=False))
    example = frame[(frame.seed == 42) & (frame.budget == 12735)].iloc[0]
    tree = Tree("leduc")
    fixed = np.load("results/baseline/leduc/strategy_10000.npz")["average_policy"]
    model = load_model("artifacts/models/value_network_fp32_seed42.pth")
    def evaluator(bits):
        candidate = quantize(model, tuple(map(int, bits.split("-"))))
        return neural_leaf(tree, Predictor(candidate))
    def trial(replaced):
        left, right = evaluator(example.mse_bits), evaluator(example.strategy_bits)
        def hybrid(group, policy, reach):
            public = tree.states[group[0][0]].public_key()
            return (right if public in replaced else left)(group, policy, reach)
        return solve(tree, fixed, hybrid, 100)[1]["exploitability"]
    keys = [s.public_key() for s in cut_states(tree)]
    base, all_changed = trial(set()), trial(set(keys))
    rows = pd.read_csv(root / "seed42/candidates.csv").set_index("bits")
    assert np.allclose([base, all_changed], rows.loc[[example.mse_bits, example.strategy_bits], "exploitability"], atol=1e-9, rtol=0)
    interventions = []
    for key in keys:
        value = trial({key})
        interventions.append(dict(board="JQK"[key[0]], history=list(key[2][0]),
                                  exploitability=value, reduction=base-value))
    result = dict(seed=42, iterations=100, budget=12735, mse_bits=example.mse_bits,
                  strategy_bits=example.strategy_bits, original=base, replace_all=all_changed,
                  interventions=interventions)
    (out / "interventions.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(sorted(interventions, key=lambda x: -x["reduction"])[:3])


if __name__ == "__main__":
    main()
