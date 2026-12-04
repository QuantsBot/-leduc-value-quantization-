# Leduc Pokerの価値ネットワーク量子化

価値ネットワークの量子化による予測誤差と、計算された戦略のexploitabilityの関係を調べる実験。

## 現在の状態

実験1〜7の初期パイプラインを実装し、段階ごとに検証・実行中。
詳細は[実験記録](docs/progress.md)と[ゲーム仕様](docs/game_specification.md)を参照。

## 動作確認

Python 3.12以上の環境で実行する。

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[test]"
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m leducq.baseline --game kuhn --checkpoints 100 1000 5000 10000
.venv/Scripts/python.exe -m leducq.baseline --game leduc --checkpoints 100 1000 5000 10000
```

結果は`results/baseline/<game>/`にCSV、グラフ、戦略・CFVのNPZ、環境情報として保存する。
全ゲーム木を列挙する決定的な実装で、CFR自体には乱数を使用しない。

## 教師データ・学習・量子化の再実行

```powershell
.venv/Scripts/python.exe -m leducq.dataset --mode fixed --samples 1000
.venv/Scripts/python.exe -m leducq.dataset --mode equilibrium --samples 100 --teacher-iterations 1000
.venv/Scripts/python.exe -m leducq.network artifacts/datasets/fixed_1000_seed42.npz --seeds 42 43 44 45 46
.venv/Scripts/python.exe -m leducq.depth_baseline
.venv/Scripts/python.exe -m leducq.compare artifacts/datasets/fixed_1000_seed42.npz --seeds 42 43 44 45 46 --iterations 100
```

保存したデータ・モデルは`artifacts/`、量子化候補の比較は`results/quantization_fixed/`。
依存バージョンは`requirements-lock.txt`。CPU版PyTorchは公式CPU用indexから取得した。
実装指示書の受領範囲は7-6の途中までで、それ以降の要件は未受領。

## 実験の順序

1. CFRと、情報集合に基づく最適応答の動作確認。
2. Leduc Pokerで教師データを生成し、高精度の価値ネットワークを学習。
3. 同一モデルの量子化前後で予測誤差とexploitabilityを比較。
4. 同一メモリ制約で、予測誤差に基づく精度配分とexploitabilityに基づく精度配分を比較。

訪問前の予備実験では、まず1〜3の小規模な実行を目指す。

## 記録する内容

- コードのcommit、実行コマンド、依存環境、使用機器
- 乱数seed、学習条件、探索打ち切り位置、CFR反復回数
- データ分割と精度配分の選択条件
- 予測誤差、exploitability、実行時間、容量
- 観察結果、限界、次の実験

模擬量子化と低ビット形式での保存・実行を区別する。未測定のメモリ削減や高速化は主張しない。

## GitHubへの記録

実装、動作確認、実験結果のまとまりごとにcommitし、接続先の設定後にpushする。
研究計画書や訪問用資料は、このリポジトリには含めない。
