# Numerai Tournament — Score Tracker

Metric: **Corr / TC / FNCv3 / MMC** (higher is better)
評価: ラウンド単位（毎週更新）、主指標 = Corr（相関）

---

## Numerai基礎知識

- **データ形式**: 匿名化された金融特徴量（era=週単位）
- **ターゲット**: `target` (0〜1の5値: 0, 0.25, 0.5, 0.75, 1.0)
- **評価指標**:
  - **Corr**: 各era内での予測と実績の順位相関の平均
  - **TC (True Contribution)**: ポートフォリオへの貢献度
  - **FNCv3**: Feature Neutral Correlationの改良版
  - **MMC**: Meta Model Contribution
- **提出方法**: APIまたはウェブUIで毎週提出（締切: 月曜UTC正午）
- **評価期間**: 提出から約4週間後にスコア確定（live round）

---

## ベースライン

| # | 手法 | 前処理 | モデル | Valid-Corr | Valid-Sharpe | LB-Corr | 備考 |
|---|------|--------|--------|------------|--------------|---------|------|
| 0 | **Baseline LGBM** | small(42), last 200 train / 100 val eras | LGBM(n=2000,lr=0.001,depth=6,ff=0.1) | 0.0045 | 0.3590 | — | RAM制約。63%正 |

---

## 打ち手ログ

| # | 手法 | 前処理 | モデル | Valid-Corr | Valid-Sharpe | LB-Corr | Δ vs Base | 備考 |
|---|------|--------|--------|------------|--------------|---------|-----------|------|
| — | — | — | — | — | — | — | — | 実装待ち |

---

## 試す打ち手リスト

- [x] 1. Exampleモデル(LightGBM)でベースライン確立 → Corr=0.0045, Sharpe=0.36
- [ ] 2. Feature Neutralizationの効果検証
- [ ] 3. Era-boosting（低パフォーマンスeraを重み付け）
- [ ] 4. アンサンブル（複数モデルの平均）
- [ ] 5. Target engineeringの検証

---

## Notes

- データDL: `numerapi`ライブラリ使用、`input/numerai/`に保存
- 提出スクリプト: `src/numerai/submit.py`
- バリデーション戦略: era単位の時系列分割（シャッフル禁止）
- 公式ドキュメント: https://docs.numer.ai/
