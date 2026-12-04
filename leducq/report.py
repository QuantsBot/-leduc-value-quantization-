"""Render scientific figures and a compact, caveated summary from saved CSVs."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", nargs="?", type=Path, default=Path("results/quantization_fixed"))
    args = p.parse_args()
    summary = json.loads((args.directory / "summary.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    table = []
    for report in summary["seeds"]:
        seed = report["seed"]
        rows = pd.read_csv(args.directory / f"seed{seed}/candidates.csv")
        axes[0].scatter(rows.validation_mse, rows.exploitability, s=14, alpha=.6, label=f"seed {seed}")
        axes[1].scatter(rows.packed_payload_bytes, rows.exploitability, s=14, alpha=.6)
        for budget in sorted({x["budget_bytes"] for x in report["selections"]}):
            mse, strategy = [next(x for x in report["selections"] if x["budget_bytes"] == budget and x["objective"] == objective)
                             for objective in ("validation_mse", "exploitability")]
            table.append({"seed": seed, "budget_bytes": budget, "mse_bits": mse["bits"],
                "strategy_bits": strategy["bits"], "mse_selected_exploitability": mse["exploitability"],
                "strategy_selected_exploitability": strategy["exploitability"],
                "different_bits": mse["bits"] != strategy["bits"]})
    axes[0].set(xlabel="Validation CFV MSE", ylabel="Full-game exploitability", title="64 allocations per FP32 model")
    axes[0].legend(fontsize=8)
    axes[1].set(xlabel="Packed payload including biases/scales (bytes)", ylabel="Full-game exploitability", title="Storage / strategy tradeoff")
    for ax in axes:
        ax.grid(alpha=.2)
    teacher = summary.get("teacher", "fixed")
    fig.suptitle(f"Teacher={teacher}; fixed continuation; {summary['iterations']} CFR iterations")
    fig.tight_layout(); fig.savefig(args.directory / "comparison.png", dpi=180); plt.close(fig)
    pd.DataFrame(table).to_csv(args.directory / "selection_comparison.csv", index=False)
    lines = ["# 固定継続戦略で評価する初期量子化比較", "",
        f"教師値の種類：{teacher}。", "",
        f"各候補のCFR反復回数：{summary['iterations']}。モデルseed数：{len(summary['seeds'])}。", "",
        "同じFP32モデルから64候補を生成し、同じ容量上限で検証MSEとゲーム全体のExploitabilityをそれぞれ最小化した。", "",
        "| seed | 容量上限(byte) | MSEで選択した精度 | 戦略性能で選択した精度 | 前者のExploitability | 後者のExploitability |",
        "| --- | ---: | --- | --- | ---: | ---: |"]
    for row in table:
        lines.append(f"| {row['seed']} | {row['budget_bytes']} | {row['mse_bits']} | {row['strategy_bits']} | {row['mse_selected_exploitability']:.6f} | {row['strategy_selected_exploitability']:.6f} |")
    lines += ["", "## 解釈の限界", "",
        "評価は固定継続戦略。教師値がequilibrium（A）の場合は継続価値の不一致も含む。fixed（B）の結果と混ぜない。",
        "戦略性能による選択と評価は同じゲームを用いるため、後者が良いこと自体は汎化や新手法の有効性の証拠ではない。",
        "異なる精度配分が選択されるかを確認するための列挙であり、十分な反復数・追加条件での再検証が必要。",
        "予測誤差、有限回CFRの誤差、固定継続戦略の制約、量子化誤差を分離して解釈する必要がある。",
        "Fake QuantizationをFP32で実行している。保存容量の削減を推論の高速化や実行メモリの削減と解釈しない。", ""]
    (args.directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
    # Training curves come directly from the stored history, not interpolated measurements.
    fig, ax = plt.subplots(figsize=(7, 4))
    for file in sorted(Path(summary.get("model_directory", "artifacts/models")).glob("*.json")):
        record = json.loads(file.read_text(encoding="utf-8"))
        ax.plot([x["epoch"] for x in record["history"]], [x["validation_mse"] for x in record["history"]], label=f"seed {record['seed']}")
    ax.set(xlabel="Epoch", ylabel="Validation MSE", title="FP32 MLP validation loss")
    ax.set_yscale("log"); ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(args.directory / "training.png", dpi=180); plt.close(fig)


if __name__ == "__main__":
    main()
