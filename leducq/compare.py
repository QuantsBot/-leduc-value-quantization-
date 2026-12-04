"""Controlled fixed-continuation experiment: Oracle, FP32, 64 PTQ candidates.

Selection uses validation MSE OR full-game exploitability under equal budgets.
The same game's exploitability is an optimization objective, not held-out game
generalization. Only selected allocations are scored on the reserved test set.
"""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
from .cfr import Tree
from .public import install_cut, DepthCFR, encode, group_ranges
from .dataset import Teachers
from .network import load_model, Predictor, metrics
from .quantization import allocations, quantize, storage


def neural_leaf(tree, predictor):
    last_reach, values = None, None
    positions = {}
    def evaluate(group, policy, reach):
        nonlocal last_reach, values, positions
        if last_reach is not reach:
            groups = tree.cut_groups
            inputs = [encode(tree.states[g[0][0]], group_ranges(tree, g, reach)) for g in groups]
            values = predictor(np.stack(inputs))
            positions = {id(g): i for i, g in enumerate(groups)}
            last_reach = reach
        return values[positions[id(group)]]
    return evaluate


def solve(tree, fixed, evaluator, iterations):
    install_cut(tree, evaluator)
    solver = DepthCFR(tree, fixed)
    start = time.perf_counter()
    policy = solver.run(iterations)
    solve_seconds = time.perf_counter()-start
    # tree.evaluate uses EV and exact BR to REAL terminal payoffs, ignoring NN.
    result = tree.evaluate(policy)
    result["strategy_seconds"] = solve_seconds
    return policy, result, solver


def select(rows, budget, objective):
    feasible = [r for r in rows if r["packed_payload_bytes"] <= budget]
    if not feasible:
        raise ValueError("No feasible allocation")
    return min(feasible, key=lambda r: (r[objective], r["packed_payload_bytes"], r["bits"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--model-dir", type=Path, default=Path("artifacts/models"))
    p.add_argument("--output", type=Path, default=Path("results/quantization_fixed"))
    p.add_argument("--policy", type=Path, default=Path("results/baseline/leduc/strategy_10000.npz"))
    args = p.parse_args()
    data = dict(np.load(args.dataset)); val = data["split"] == 1; test = data["split"] == 2
    metadata_path = args.dataset.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    tree = Tree("leduc"); fixed = np.load(args.policy)["average_policy"]
    teachers = Teachers(tree, fixed)
    args.output.mkdir(parents=True, exist_ok=True)
    _, oracle, _ = solve(tree, fixed, teachers.oracle(tree), args.iterations)
    summary = {"iterations": args.iterations, "oracle": oracle, "seeds": [],
               "teacher": metadata.get("mode", "unknown"), "dataset": args.dataset.as_posix(),
               "model_directory": args.model_dir.as_posix(),
               "oracle_definition": "Exact B fixed-continuation oracle, even when the neural teacher is A.",
               "precision": "32=FP32;16=INT16;8=INT8;4=INT4",
               "selection_note": "Full-game exploitability is used for selection in the SAME game; no held-out game generalization claim.",
               "capacity_note": "Budget includes packed weights, FP32 biases/scales and format metadata, excluding NPZ container headers.",
               "limitation": "Initial iteration budget; not evidence of converged strategies or research hypotheses."}
    fixed_labels = np.array([teachers.value(i, r) for i, r in zip(data["state_ids"], data["ranges"])])
    summary["teacher_vs_fixed_continuation_mse"] = float(np.mean((fixed_labels-data["y"])**2))
    summary["teacher_mismatch_note"] = "For A this includes teacher solver error and continuation mismatch; it is not NN prediction error."
    for seed in args.seeds:
        out = args.output / f"seed{seed}"; out.mkdir(exist_ok=True)
        model = load_model(args.model_dir / f"value_network_fp32_seed{seed}.pth")
        base_predictor = Predictor(model)
        rows, fp_policy, fp_solver = [], None, None
        start = time.perf_counter()
        for allocation in allocations():
            candidate = quantize(model, allocation)
            predictor = Predictor(candidate)
            policy, evaluation, solver = solve(tree, fixed, neural_leaf(tree, predictor), args.iterations)
            row = {"bits": "-".join(map(str, allocation)),
                   "validation_mse": metrics(predictor(data["x"][val]), data["y"][val])["mse"],
                   **storage(model, allocation), **evaluation}
            row.pop("execution"); row.pop("npz_file_bytes")
            if allocation == (32, 32, 32):
                fp_policy, fp_solver = policy.copy(), solver
                solver.save(out / "fp32_strategy.npz")
            # Diagnostic: policy/regret changes relative to the same FP32 model.
            row["max_action_probability_change_vs_fp32"] = float(np.max(np.abs(policy-fp_policy)))
            row["max_regret_change_vs_fp32"] = float(np.max(np.abs(solver.regret-fp_solver.regret)))
            rows.append(row)
        with (out / "candidates.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        selections = []
        for uniform_bits in (4, 8, 16):
            budget = storage(model, (uniform_bits,)*3)["packed_payload_bytes"]
            for objective in ("validation_mse", "exploitability"):
                chosen = select(rows, budget, objective)
                bits = tuple(map(int, chosen["bits"].split("-")))
                predictor = Predictor(quantize(model, bits))
                entry = {"budget_bytes": budget, "objective": objective, **chosen,
                         "test": metrics(predictor(data["x"][test]), data["y"][test]),
                         "saved": storage(model, bits, out / f"selected_{uniform_bits}_{objective}.npz")}
                selections.append(entry)
        report = {"seed": seed, "scan_seconds": time.perf_counter()-start, "selections": selections,
                  "fp32": rows[0], "test_access": "Only selected allocations; never used to choose bits."}
        (out / "selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        summary["seeds"].append(report)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps({"seed": seed, "seconds": report["scan_seconds"], "fp32_exploitability": rows[0]["exploitability"]}), flush=True)


if __name__ == "__main__":
    main()
