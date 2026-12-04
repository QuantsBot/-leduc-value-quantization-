"""FP32 25-64-64-6 MLP, fixed teachers, grouped splits and validation selection."""
import argparse
import copy
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn


class ValueNetwork(nn.Sequential):
    def __init__(self, input_dim=25):
        super().__init__(nn.Linear(input_dim, 64), nn.ReLU(), nn.Linear(64, 64),
                         nn.ReLU(), nn.Linear(64, 6))


def metrics(pred, target):
    error = np.asarray(pred) - np.asarray(target)
    return {"mse": float(np.mean(error**2)), "mae": float(np.mean(np.abs(error))),
            "max_abs": float(np.max(np.abs(error))),
            "hand_mse": np.mean(error**2, axis=0).tolist()}


def train(dataset, seed, epochs=100, patience=20, device="cpu"):
    torch.set_num_threads(1)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = ValueNetwork(dataset["x"].shape[1]).to(device)
    x = torch.tensor(dataset["x"], device=device)
    y = torch.tensor(dataset["y"], device=device)
    train_idx = np.flatnonzero(dataset["split"] == 0)
    validation_idx = np.flatnonzero(dataset["split"] == 1)
    if not len(train_idx) or not len(validation_idx):
        raise ValueError("Empty training or validation split")
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    loss_fn = nn.MSELoss()
    rng = np.random.default_rng(seed)
    history, best, best_state, best_epoch = [], np.inf, None, 0
    start = time.perf_counter()
    for epoch in range(1, epochs+1):
        model.train()
        shuffled = rng.permutation(train_idx)
        for at in range(0, len(shuffled), 64):
            batch = shuffled[at:at+64]
            optimizer.zero_grad(); loss = loss_fn(model(x[batch]), y[batch])
            loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            tr = loss_fn(model(x[train_idx]), y[train_idx]).item()
            va = loss_fn(model(x[validation_idx]), y[validation_idx]).item()
        history.append({"epoch": epoch, "train_mse": tr, "validation_mse": va})
        if va < best:
            best, best_state, best_epoch = va, copy.deepcopy(model.state_dict()), epoch
        if epoch-best_epoch >= patience:
            break
    model.load_state_dict(best_state); model.cpu().eval()
    return model, {"seed": seed, "learning_rate": .001, "batch_size": 64, "epochs_limit": epochs,
                   "best_epoch": best_epoch, "patience": patience, "device": device,
                   "seconds": time.perf_counter()-start, "history": history,
                   "architecture": [x.shape[1], 64, 64, 6]}


class Predictor:
    """Batched NumPy FP32 inference for CPU CFR, checked against PyTorch."""
    def __init__(self, model):
        self.layers = [(m.weight.detach().cpu().numpy().copy(), m.bias.detach().cpu().numpy().copy())
                       for m in model if isinstance(m, nn.Linear)]

    def __call__(self, x):
        y = np.asarray(x, dtype=np.float32)
        for i, (w, b) in enumerate(self.layers):
            y = y @ w.T + b
            if i < len(self.layers)-1:
                y = np.maximum(y, 0)
        return y


def load_model(path):
    model = ValueNetwork()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=Path("artifacts/models"))
    args = p.parse_args(); data = dict(np.load(args.dataset))
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        model, report = train(data, seed, args.epochs, device=args.device)
        prediction = Predictor(model)(data["x"])
        report["dataset"] = args.dataset.as_posix()
        import hashlib
        report["dataset_sha256"] = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
        for i, name in enumerate(("train", "validation", "test")):
            indices = data["split"] == i
            report[name] = metrics(prediction[indices], data["y"][indices])
            report[name]["by_public_state"] = {str(int(s)): metrics(prediction[indices & (data["state_ids"] == s)],
                data["y"][indices & (data["state_ids"] == s)]) for s in np.unique(data["state_ids"][indices])}
        stem = f"value_network_fp32_seed{seed}"
        torch.save(model.state_dict(), args.output / f"{stem}.pth")
        (args.output / f"{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"seed": seed, "validation": report["validation"]["mse"], "test": report["test"]["mse"]}), flush=True)


if __name__ == "__main__":
    main()
