"""
Numerai共通ユーティリティ
- データDL / バリデーション / スコアリング / 提出
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr


# --------------------------------------------------------------------------- #
# スコアリング
# --------------------------------------------------------------------------- #

def numerai_corr(preds: pd.Series, targets: pd.Series) -> float:
    """era内のSpearman相関（Numeraiの主指標）"""
    ranked_preds = preds.rank(pct=True, method='first')
    return spearmanr(ranked_preds, targets)[0]


def per_era_corr(df: pd.DataFrame, pred_col: str, target_col: str, era_col: str) -> pd.Series:
    """era毎のCorr系列を返す"""
    def _corr(g):
        return numerai_corr(g[pred_col], g[target_col])
    return df.groupby(era_col).apply(_corr)


def sharpe(corr_series: pd.Series) -> float:
    """era-Corr系列のSharpe比 (mean/std)"""
    return corr_series.mean() / corr_series.std()


def max_drawdown(corr_series: pd.Series) -> float:
    """era-Corr系列の累積最大ドローダウン"""
    cumulative = corr_series.cumsum()
    max_so_far = cumulative.cummax()
    drawdown = cumulative - max_so_far
    return drawdown.min()


def print_validation_summary(corr_series: pd.Series, label: str = "Validation") -> None:
    """バリデーション結果のサマリ表示"""
    mean = corr_series.mean()
    std = corr_series.std()
    sr = sharpe(corr_series)
    mdd = max_drawdown(corr_series)
    pct_pos = (corr_series > 0).mean() * 100
    print(f"[{label}]")
    print(f"  Mean Corr  : {mean:.4f}")
    print(f"  Std        : {std:.4f}")
    print(f"  Sharpe     : {sr:.4f}")
    print(f"  Max DD     : {mdd:.4f}")
    print(f"  % Positive : {pct_pos:.1f}%")


# --------------------------------------------------------------------------- #
# Feature Neutralization
# --------------------------------------------------------------------------- #

def neutralize(df: pd.DataFrame, columns: list[str], neutralizers: list[str],
               proportion: float = 1.0) -> pd.DataFrame:
    """
    予測値を指定特徴量に対して中立化する。
    - proportion=1.0: 完全中立化
    - proportion=0.5: 50%中立化
    """
    scores = df[columns].copy()
    exposures = df[neutralizers].values
    # バイアス項を追加
    exposures = np.hstack([exposures, np.ones((len(exposures), 1))])\
                  .astype(float)
    scores_arr = scores.values.astype(float)
    # OLS で exposure を除去
    correction = exposures @ np.linalg.lstsq(exposures, scores_arr, rcond=None)[0]
    neutralized = scores_arr - proportion * correction
    return pd.DataFrame(neutralized, index=df.index, columns=columns)


def neutralize_series(series: pd.Series, by: pd.DataFrame,
                      proportion: float = 1.0) -> pd.Series:
    """Series版の中立化（1列のみ）"""
    df = pd.concat([series.rename('pred'), by], axis=1)
    result = neutralize(df, ['pred'], by.columns.tolist(), proportion)
    return result['pred']


# --------------------------------------------------------------------------- #
# データロード
# --------------------------------------------------------------------------- #

def load_numerai_data(input_dir: Path, split: str = 'train') -> pd.DataFrame:
    """
    input/numerai/ 以下のparquetファイルを読み込む。
    split: 'train', 'validation', 'test', 'live'
    """
    path = input_dir / f'{split}.parquet'
    if not path.exists():
        raise FileNotFoundError(
            f"{path} が見つかりません。\n"
            "先に notebooks/numerai/01_download_data.ipynb を実行してデータをDLしてください。"
        )
    return pd.read_parquet(path)


def get_feature_cols(df: pd.DataFrame, prefix: str = 'feature_') -> list[str]:
    """feature_ で始まる列名を返す"""
    return [c for c in df.columns if c.startswith(prefix)]


# --------------------------------------------------------------------------- #
# 提出ファイル作成
# --------------------------------------------------------------------------- #

def make_submission(live_df: pd.DataFrame, predictions: np.ndarray,
                    output_path: Path) -> pd.Series:
    """
    Numerai提出用ファイルを作成する。
    numerapi v2+ は .pkl 形式（pd.Series: index=id, values=prediction）が必要。
    """
    sub = pd.Series(predictions, index=live_df.index, name='prediction')
    output_path = Path(str(output_path).replace('.csv', '.pkl'))
    sub.to_pickle(output_path)
    print(f"Submission saved: {output_path}  (shape={sub.shape})")
    return sub
