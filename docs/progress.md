# 実験記録

## 2026-12-04：実験1・2の実装

KuhnとLeducのゲーム状態、同時更新CFR、期待利得版と非正規化CFV版の再帰、
情報集合単位のBest Response、Exploitability評価を実装した。

検証コマンド：`.venv/Scripts/python.exe -m pytest -q`

初回検証：8テスト成功。全終端の零和性、情報集合の整合性、
Kuhnの全純粋戦略列挙とのBest Response一致、2種類のCFR再帰の一致、
Kuhnの理論値への収束を確認した。

受領した実装指示書は7-6の途中で終了している。続きは未受領。
