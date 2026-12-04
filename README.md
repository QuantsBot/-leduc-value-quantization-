# Leduc Pokerの価値ネットワーク量子化

価値ネットワークの量子化による予測誤差と、計算された戦略のexploitabilityの関係を調べる実験。

## 現在の状態

実験1・2のゲーム、CFR、Best Responseを実装。量子化実験は未実施。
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
