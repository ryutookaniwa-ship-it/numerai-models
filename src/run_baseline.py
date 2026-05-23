"""
Numerai ベースライン実行スクリプト（低メモリ対応）
- train: 最新200 era
- validation: 最新100 era
- features: small set (42個)
"""
import sys
sys.path.append('.')

import gc
import json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
from lightgbm import LGBMRegressor
from datetime import datetime

from src.numerai.numerai_config import (
    INPUT_DIR, SUBMISSIONS_DIR, TARGET_COL, ERA_COL, LGBM_PARAMS
)
from src.numerai.numerai_utils import (
    per_era_corr, print_validation_summary, make_submission
)

# --- 設定 ---
N_TRAIN_ERAS = 200
N_VAL_ERAS   = 100

# --- Feature set ---
with open(INPUT_DIR / 'features.json') as f:
    feat_meta = json.load(f)
feature_cols = feat_meta['feature_sets']['small']
cols = [ERA_COL, TARGET_COL] + feature_cols
print(f'Features: {len(feature_cols)} (small set)')

# --- trainのera取得（pyarrow.computeでメモリ節約） ---
print('Train era一覧取得中...')
t = pq.read_table(INPUT_DIR / 'train.parquet', columns=[ERA_COL])
all_train_eras = sorted(pc.unique(t[ERA_COL]).to_pylist())
del t; gc.collect()
recent_train_eras = all_train_eras[-N_TRAIN_ERAS:]
print(f'Train: 最新{N_TRAIN_ERAS}era ({recent_train_eras[0]} ~ {recent_train_eras[-1]})')

# --- Train読み込み ---
print('Train読み込み中...')
train = pq.read_table(
    INPUT_DIR / 'train.parquet',
    columns=cols,
    filters=[(ERA_COL, 'in', recent_train_eras)]
).to_pandas()
print(f'Train shape: {train.shape}')

# --- Validation era取得（pyarrow.computeでメモリ節約） ---
print('Validation era一覧取得中...')
v = pq.read_table(INPUT_DIR / 'validation.parquet', columns=[ERA_COL])
all_val_eras = sorted(pc.unique(v[ERA_COL]).to_pylist())
del v; gc.collect()
recent_val_eras = all_val_eras[-N_VAL_ERAS:]
print(f'Val: 最新{N_VAL_ERAS}era ({recent_val_eras[0]} ~ {recent_val_eras[-1]})')

# --- Validation読み込み ---
print('Validation読み込み中...')
val = pq.read_table(
    INPUT_DIR / 'validation.parquet',
    columns=cols,
    filters=[(ERA_COL, 'in', recent_val_eras)]
).to_pandas()
print(f'Val shape: {val.shape}')
gc.collect()

# --- 学習 ---
X_train = train[feature_cols].values.astype(np.float32)
y_train = train[TARGET_COL].values
del train; gc.collect()

print('学習中...')
model = LGBMRegressor(**LGBM_PARAMS)
model.fit(X_train, y_train)
print('学習完了')
del X_train, y_train; gc.collect()

# --- Validation評価 ---
X_val = val[feature_cols].values.astype(np.float32)
val = val[[ERA_COL, TARGET_COL]].copy()
val['pred'] = model.predict(X_val)
del X_val; gc.collect()

val['pred'] = val.groupby(ERA_COL)['pred'].rank(pct=True, method='first')
corr_series = per_era_corr(val, 'pred', TARGET_COL, ERA_COL)
print()
print_validation_summary(corr_series, label=f'Baseline LGBM (small, last {N_TRAIN_ERAS}t/{N_VAL_ERAS}v eras)')

# --- 提出ファイル ---
print('\nLive予測中...')
live = pd.read_parquet(INPUT_DIR / 'live.parquet', columns=feature_cols)
live_preds = pd.Series(
    model.predict(live.values.astype(np.float32)),
    index=live.index
).rank(pct=True, method='first')

ts = datetime.now().strftime('%Y%m%d_%H%M')
sub_path = SUBMISSIONS_DIR / f'baseline_lgbm_{ts}.pkl'
live_preds.to_pickle(sub_path)
print(f'Submission saved: {sub_path}  (shape={live_preds.shape})')
