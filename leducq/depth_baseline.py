"""Compare fixed-continuation Oracle and FP32 at CFR iteration checkpoints."""
import argparse
import csv
import time
from pathlib import Path
import numpy as np
from .cfr import Tree
from .public import install_cut, DepthCFR
from .dataset import Teachers
from .network import load_model, Predictor
from .compare import neural_leaf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("artifacts/models/value_network_fp32_seed42.pth"))
    p.add_argument("--policy", type=Path, default=Path("results/baseline/leduc/strategy_10000.npz"))
    p.add_argument("--checkpoints", type=int, nargs="+", default=[100, 1000, 5000, 10000])
    p.add_argument("--output", type=Path, default=Path("results/depth_baseline"))
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    fixed = np.load(args.policy)["average_policy"]
    rows = []
    for mode in ("oracle", "fp32"):
        t = Tree("leduc")
        if mode == "oracle":
            teachers = Teachers(t, fixed); evaluator = teachers.oracle(t)
        else:
            evaluator = neural_leaf(t, Predictor(load_model(args.model)))
        install_cut(t, evaluator); solver = DepthCFR(t, fixed)
        start = time.perf_counter()
        for n in sorted(set(args.checkpoints)):
            solver.run(n-solver.iterations)
            result = {"mode": mode, "iterations": n, "elapsed_seconds": time.perf_counter()-start,
                      **t.evaluate(solver.average_policy())}
            rows.append(result)
            solver.save(args.output / f"{mode}_{n}.npz")
            print(result, flush=True)
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
