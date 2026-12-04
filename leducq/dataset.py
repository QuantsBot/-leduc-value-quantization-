"""Generate immutable teacher datasets. A=equilibrium, B=fixed continuation."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from .cfr import Tree
from .public import Continuation, cut_states, encode, group_ranges


class Teachers:
    def __init__(self, tree, policy):
        self.states = cut_states(tree)
        self.by_key = {s.public_key(): i for i, s in enumerate(self.states)}
        self.continuations = [Continuation(s, tree, policy) for s in self.states]
        # Fixed-strategy CFV is linear in opponent reach. Exact basis queries
        # cache the value map, without refitting a strategy for each example.
        self.maps = []
        for continuation in self.continuations:
            columns = []
            for j in range(6):
                ranges = np.zeros(6); ranges[j] = 1
                columns.append(continuation.value(ranges.reshape(2, 3)))
            self.maps.append(np.stack(columns, axis=1))
        self.maps = np.stack(self.maps)

    def value(self, index, ranges, mode="fixed", iterations=1000):
        if mode == "fixed":
            return self.maps[index] @ np.asarray(ranges).ravel()
        return self.continuations[index].value(ranges, mode, iterations)

    def oracle(self, tree):
        def evaluate(group, policy, reach):
            s = tree.states[group[0][0]]
            return self.value(self.by_key[s.public_key()], group_ranges(tree, group, reach))
        return evaluate


def generate(teachers, samples, seed=42, mode="fixed", iterations=1000, snapshots=None):
    rng = np.random.default_rng(seed)
    x, y, ranges_all, state_ids, sources, groups = [], [], [], [], [], []
    for j in range(samples):
        index = int(rng.integers(len(teachers.states)))
        if snapshots is not None and j % 4 == 0:
            # Each CFR iteration is a single split group, including correlated
            # ranges at different public states from the same trajectory.
            snapshot = j//4 % len(snapshots)
            ranges = snapshots[snapshot][index]
            source, group = "cfr", "cfr-trajectory"
        else:
            # Related variations of a latent draw share a split group.
            alpha = [.1, 1., 10.][j % 3]
            ranges = rng.dirichlet(np.full(3, alpha), size=2)
            ranges *= rng.uniform(.1, 3, (2, 1))
            ranges = np.minimum(ranges, 1)
            if j % 10 == 0:
                ranges[0, j % 3] = 0
            source = "random"
            group = "random-" + hashlib.sha256(np.round(ranges, 2).tobytes()).hexdigest()[:16]
        x.append(encode(teachers.states[index], ranges))
        y.append(teachers.value(index, ranges, mode, iterations))
        ranges_all.append(ranges); state_ids.append(index); sources.append(source); groups.append(group)
    return dict(x=np.asarray(x, dtype=np.float32), y=np.asarray(y, dtype=np.float32),
                ranges=np.asarray(ranges_all), state_ids=np.asarray(state_ids),
                source=np.asarray(sources), groups=np.asarray(groups))


def split_groups(groups, seed=42):
    unique = np.unique(groups)
    rng = np.random.default_rng(seed); rng.shuffle(unique)
    n = len(unique)
    if n < 10:
        raise ValueError("At least 10 independent range groups are required")
    a, b = int(n*.8), int(n*.9)
    labels = {g: 0 if i < a else 1 if i < b else 2 for i, g in enumerate(unique)}
    # CFR trajectories are kept in training; they are not independent test data.
    if "cfr-trajectory" in labels:
        labels["cfr-trajectory"] = 0
    return np.array([labels[g] for g in groups])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["fixed", "equilibrium"], required=True)
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--teacher-iterations", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--policy", type=Path, default=Path("results/baseline/leduc/strategy_10000.npz"))
    p.add_argument("--output", type=Path, default=Path("data"))
    args = p.parse_args()
    tree = Tree("leduc"); policy = np.load(args.policy)["average_policy"]
    start = time.perf_counter(); teachers = Teachers(tree, policy)
    # Method A range source: snapshots collected from ordinary CFR, including
    # distinct current policies. No learned model participates in generation.
    from .cfr import CFR
    from .public import install_cut
    collector = Tree("leduc"); install_cut(collector, lambda *unused: None)
    solver = CFR(tree)
    snapshots = []
    for _ in range(10):
        solver.run(10)
        reach = tree.reach(solver.current_policy())
        snapshots.append([group_ranges(tree, group, reach) for group in collector.cut_groups])
    dataset = generate(teachers, args.samples, args.seed, args.mode, args.teacher_iterations, snapshots)
    dataset["split"] = split_groups(dataset["groups"], args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    name = f"{args.mode}_{args.samples}_seed{args.seed}"
    np.savez_compressed(args.output / f"{name}.npz", **dataset)
    # Compare fixed and resolved labels without confusing them as equivalents.
    mismatch = []
    quality = []
    for index in range(min(3, args.samples)):
        sid = dataset["state_ids"][index]; ranges = dataset["ranges"][index]
        estimates = [teachers.value(sid, ranges, "equilibrium", n) for n in (1000, 5000, 10000)]
        mismatch.append(float(np.mean((estimates[-1]-teachers.value(sid, ranges))**2)))
        quality.append({"sample": index, "delta_1000_5000_max_abs": float(np.max(np.abs(estimates[0]-estimates[1]))),
                        "delta_5000_10000_max_abs": float(np.max(np.abs(estimates[1]-estimates[2])))})
    import hashlib
    metadata = {"mode": args.mode, "samples": args.samples, "seed": args.seed,
        "teacher_iterations": args.teacher_iterations if args.mode == "equilibrium" else None,
        "cfv_scale": "absolute physical deal probability 1/120; own reach excluded",
        "input": "25 dimensions; raw reaches, board, history, paid/10, player",
        "policy_sha256": hashlib.sha256(args.policy.read_bytes()).hexdigest(),
        "generation_seconds_including_quality_checks": time.perf_counter()-start,
        "split_sizes": np.bincount(dataset["split"], minlength=3).tolist(),
        "teacher_quality_checks": quality, "A_vs_B_mse_on_three_examples": mismatch,
        "limitation": "Three convergence checks are diagnostics, not a certificate for all teacher labels."}
    (args.output / f"{name}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
