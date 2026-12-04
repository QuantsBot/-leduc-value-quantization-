"""Boundary and reached-distribution diagnostics for the fixed teacher control."""
import json
from pathlib import Path
import numpy as np
from .cfr import Tree
from .dataset import Teachers
from .public import encode, install_cut, group_ranges
from .network import Predictor, load_model, metrics


def main():
    tree = Tree("leduc")
    fixed = np.load("results/baseline/leduc/strategy_10000.npz")["average_policy"]
    teachers = Teachers(tree, fixed)
    predictor = Predictor(load_model("artifacts/models/value_network_fp32_seed42.pth"))
    zero_x = np.stack([encode(s, np.zeros((2, 3))) for s in teachers.states])
    zero_predictions = predictor(zero_x)
    report = {"all_zero_reaches_expected_cfv": 0.,
              "all_zero_reaches_predicted_max_abs": float(np.max(np.abs(zero_predictions))),
              "interpretation": "Unconstrained MLP may violate exact CFV boundary identities. This is a diagnostic, not a test-set tuning step.",
              "reached_distributions": []}
    install_cut(tree, lambda *unused: None)
    for n in (100, 1000, 5000, 10000):
        path = Path(f"results/depth_baseline/fp32_{n}.npz")
        policy = np.load(path)["current_policy"]
        reach = tree.reach(policy)
        x, y = [], []
        for group in tree.cut_groups:
            s = tree.states[group[0][0]]; ranges = group_ranges(tree, group, reach)
            x.append(encode(s, ranges)); y.append(teachers.value(teachers.by_key[s.public_key()], ranges))
        report["reached_distributions"].append({"iterations": n, **metrics(predictor(np.stack(x)), np.stack(y))})
    Path("results/fp32_boundary_diagnostics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
