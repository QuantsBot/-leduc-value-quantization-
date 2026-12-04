"""CLI: python -m leducq.baseline --game kuhn --checkpoints 100 1000 5000 10000."""
import argparse
import csv
import json
import platform
import subprocess
import time
from pathlib import Path
import numpy as np
from .cfr import Tree, CFR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", choices=["kuhn", "leduc"], required=True)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[100, 1000, 5000, 10000])
    parser.add_argument("--output", type=Path, default=Path("results/baseline"))
    args = parser.parse_args()
    if min(args.checkpoints) < 1:
        parser.error("Checkpoints must be positive")
    output = args.output / args.game
    output.mkdir(parents=True, exist_ok=True)
    t = Tree(args.game); solver = CFR(t)
    rows = []
    start = time.perf_counter()
    for checkpoint in sorted(set([0] + args.checkpoints)):
        solver.run(checkpoint - solver.iterations)
        metrics = t.evaluate(solver.average_policy())
        row = {"iterations": checkpoint, "elapsed_seconds": time.perf_counter()-start, **metrics}
        rows.append(row)
        solver.save(output / f"strategy_{checkpoint}.npz")
        print(json.dumps(row), flush=True)
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    metadata = {"game": args.game, "update": "simultaneous vanilla CFR", "recursion": "unnormalized CFV",
        "chance": "full traversal of physical-card deals", "seed": None,
        "seed_note": "Deterministic full-tree CFR; no sampling", "python": platform.python_version(),
        "numpy": np.__version__, "platform": platform.platform(), "processor": platform.processor(),
        "nodes": len(t.states), "information_sets": len(t.keys),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dirty_source": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
        "checkpoints": args.checkpoints}
    (output / "environment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot([r["iterations"] for r in rows], [r["exploitability"] for r in rows], "o-")
    ax.set(xlabel="CFR iterations", ylabel="Exploitability (ante units)", title=f"{args.game}: simultaneous CFR")
    ax.set_xscale("symlog", linthresh=100); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(output / "exploitability.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
