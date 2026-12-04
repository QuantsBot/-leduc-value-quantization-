"""Recompute A labels with zero boundary reach after averaging correction.

Nonzero constant boundary own weights cancel in normalized average policies.
Zero boundary weights previously erased those policies; all affected rows and
the small convergence diagnostic are regenerated, with a migration record.
For a new dataset use leducq.dataset, which already includes the correction.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from .cfr import Tree
from .dataset import Teachers


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    p.add_argument("--policy", type=Path, default=Path("results/baseline/leduc/strategy_10000.npz"))
    args = p.parse_args()
    data = dict(np.load(args.dataset))
    metadata_path = args.dataset.with_suffix(".json")
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    if meta["mode"] != "equilibrium":
        raise ValueError("This migration applies only to A equilibrium labels")
    teachers = Teachers(Tree("leduc"), np.load(args.policy)["average_policy"])
    indices = np.flatnonzero((data["ranges"] == 0).any(axis=(1, 2)))
    start = time.perf_counter()
    for j, index in enumerate(indices):
        data["y"][index] = teachers.value(data["state_ids"][index], data["ranges"][index], "equilibrium", meta["teacher_iterations"])
        if (j+1) % 10 == 0:
            print(f"Regenerated {j+1}/{len(indices)} zero-boundary labels", flush=True)
    meta["teacher_quality_checks"], meta["A_vs_B_mse_on_three_examples"] = [], []
    for index in range(min(3, len(data["x"]))):
        sid, ranges = data["state_ids"][index], data["ranges"][index]
        values = [teachers.value(sid, ranges, "equilibrium", n) for n in (1000, 5000, 10000)]
        meta["teacher_quality_checks"].append({"sample": index,
            "delta_1000_5000_max_abs": float(np.max(np.abs(values[0]-values[1]))),
            "delta_5000_10000_max_abs": float(np.max(np.abs(values[1]-values[2])))})
        meta["A_vs_B_mse_on_three_examples"].append(float(np.mean((values[-1]-teachers.value(sid, ranges))**2)))
    meta["migration"] = {"correction": "Continuation average excludes initial own range, including zero boundary weights",
                         "regenerated_rows": indices.tolist(), "seconds": time.perf_counter()-start}
    np.savez_compressed(args.dataset, **data)
    metadata_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta["migration"]), flush=True)


if __name__ == "__main__":
    main()
