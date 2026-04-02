"""
專案配置設定
Project Configuration Settings
"""
from pathlib import Path

# 基礎路徑
BASE_DIR = Path(__file__).parent.parent.parent
DATA_DIR = BASE_DIR / "data"
FIGURES_DIR = BASE_DIR / "figures"
MODELS_DIR = BASE_DIR / "models"

# 數據文件
DATA_FILE = DATA_DIR / "creditcard.csv"

# 數據分割比例
TEST_SIZE = 0.2
RANDOM_STATE = 42

# 模型評估指標
PRIMARY_METRIC = "auprc"  # Area Under Precision-Recall Curve
SECONDARY_METRICS = ["auc_roc", "precision", "recall", "f1", "accuracy"]

# 圖表設置
FIGURE_DPI = 150
FIGURE_DPI_HIGH = 300

# 日誌設置
LOG_LEVEL = "INFO"
