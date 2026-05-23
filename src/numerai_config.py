"""
Numerai Tournament Configuration
"""
from pathlib import Path

# --- Project Root ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# --- Competition ---
COMPETITION_NAME = 'numerai'

# --- Paths ---
INPUT_DIR = PROJECT_ROOT / 'input' / COMPETITION_NAME
OUTPUT_DIR = PROJECT_ROOT / 'output' / COMPETITION_NAME

SUBMISSIONS_DIR = OUTPUT_DIR / 'submissions'
MODELS_DIR = OUTPUT_DIR / 'models'
LOGS_DIR = OUTPUT_DIR / 'logs'

# --- Auto-create directories ---
for d in [INPUT_DIR, SUBMISSIONS_DIR, MODELS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# --- Numerai specific ---
DATASET_VERSION = 'v5.2'
TOURNAMENT_NAME = 'numerai'   # 'numerai', 'crypto', 'signals'
TARGET_COL = 'target'         # v5.2のメインターゲット
ERA_COL = 'era'
FEATURE_PREFIX = 'feature_'

# --- Validation strategy ---
# Numeraiはera単位の時系列データ。シャッフル禁止。
# バリデーション: 末尾20%のeraをValidationに使用
VALIDATION_SPLIT = 0.2
N_CV_SPLITS = 5            # PurgedGroupKFold用のfold数
EMBARGO_SIZE = 4           # eraをまたぐリーク防止の embargo期間（era数）

# --- Model parameters ---
RANDOM_STATE = 42

LGBM_PARAMS = {
    # 公式推奨: n_estimators=20000, lr=0.001, max_depth=6
    # メモリ制約のため暫定値。RAM十分な環境では公式値を使うこと
    'n_estimators': 2000,
    'learning_rate': 0.001,    # 公式: 0.001
    'max_depth': 6,            # 公式: 6 (Deep版は10)
    'num_leaves': 63,
    'colsample_bytree': 0.1,   # feature_fraction: Numeraiでは低めが安定
    'subsample': 0.5,
    'min_child_samples': 300,
    'reg_alpha': 0.0,
    'reg_lambda': 0.01,
    'n_jobs': -1,
    'random_state': RANDOM_STATE,
    'verbose': -1,
}

# 公式推奨フルパラメータ（RAM 16GB+ 環境向け）
LGBM_PARAMS_FULL = {
    'n_estimators': 20000,
    'learning_rate': 0.001,
    'max_depth': 6,
    'num_leaves': 63,
    'colsample_bytree': 0.1,
    'subsample': 0.5,
    'min_child_samples': 300,
    'reg_alpha': 0.0,
    'reg_lambda': 0.01,
    'n_jobs': -1,
    'random_state': RANDOM_STATE,
    'verbose': -1,
}

# --- Target ---
# Numerai v5.2のターゲット群（マルチターゲット学習用）
TARGET_CANDIDATES = [
    'target_victor_20',
    'target_xerxes_20',
    'target_ralph_20',
    'target_sam_20',
    'target_ender_20',
]

# --- Feature neutralization ---
NEUTRALIZE = True
NEUTRALIZE_PROPORTION = 1.0   # 1.0=完全中立化, 0.5=部分中立化
