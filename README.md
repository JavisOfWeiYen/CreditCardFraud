# 信用卡詐欺偵測專案 (Credit Card Fraud Detection)

## 專案說明
此專案用於分析和建立信用卡詐欺偵測模型。採用模組化設計和設計模式，支援多種機器學習算法和採樣技術。

## 數據來源
Kaggle: Credit Card Fraud Detection
- URL: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- 數據集：2013 年 9 月歐洲持卡人信用卡交易數據（兩天）
- **類別不平衡**: 492 筆詐欺 (0.172%) vs 284,315 筆正常
- **特徵**: V1-V28 為 PCA 轉換後的特徵，Time 和 Amount 為原始特徵
- **建議評估指標**: AUPRC (Area Under Precision-Recall Curve)，而非準確率

## 目錄結構
```
credit_card_fraud/
├── data/              # 數據文件（已加入 .gitignore，不會 commit 到 GitHub）
│   ├── creditcard.csv
│   └── archive.zip
├── figures/           # 分析產生的圖表
├── models/            # 訓練好的模型（可選）
├── src/               # Python 源碼
│   ├── config/        # 配置設定
│   ├── utils/         # 工具函數
│   │   ├── data_loader.py
│   │   ├── visualizer.py
│   │   └── metrics.py
│   ├── models/        # 模型定義
│   │   ├── base.py            # 基礎模型（Strategy Pattern）
│   │   ├── logistic_regression.py
│   │   ├── random_forest.py
│   │   ├── xgboost.py
│   │   ├── lightgbm.py
│   │   └── sampling.py        # 採樣技術
│   ├── optimizers/    # 超參數優化（Decorator Pattern）
│   │   ├── base_optimizer.py
│   │   ├── optuna_optimizer.py
│   │   └── __init__.py
│   ├── main.py                # 簡易入口
│   ├── run_experiments.py     # 完整實驗入口
│   ├── 04_hyperparameter_optimization.py  # Optuna 優化
│   └── 05_optimization_with_decorator.py  # 裝飾器模式範例
├── .gitignore
├── requirements.txt
└── README.md
```

## 設計模式

### 1. Strategy Pattern（策略模式）
- `BaseModel`: 定義模型介面
- 具體模型：`LogisticRegressionModel`, `RandomForestModel`, `XGBoostModel`, `LightGBMModel`
- 可輕鬆替換或新增模型

### 2. Template Method Pattern（模板方法模式）
- `BaseModel.train()`: 定義訓練流程
- 子類別實作 `build_model()` 和 `evaluate()`

### 3. Factory Pattern（工廠模式）
- `SamplingFactory`: 根據類型創建採樣器
- `DataLoader`: 統一數據載入介面

### 4. Decorator Pattern（裝飾器模式）
- `ModelOptimizerDecorator`: 為現有模型添加優化功能
- **不修改原模型**，將優化作為外圍工作
- 符合開閉原則（Open-Closed Principle）

### 5. Adapter Pattern（适配器模式）
- `BaseOptimizer`: 統一優化器介面
- `OptunaOptimizer`: 適配 Optuna 框架
- 可適配任何模型，不依賴具體實現

## 安裝依賴

```bash
# 建立虛擬環境
python3 -m venv .venv

# 啟用虛擬環境
source .venv/bin/activate

# 安裝依賴套件
pip install -r requirements.txt
```

### 依賴清單
```
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.2.0
xgboost>=2.0.0
lightgbm>=4.0.0
imbalanced-learn>=0.12.0
```

## 執行分析

### 簡易模式（快速運行）
```bash
cd credit_card_fraud
python3 src/main.py
```

### 完整實驗（推薦）
```bash
cd credit_card_fraud
python3 src/run_experiments.py
```

### 超參數優化（Optuna）
```bash
cd credit_card_fraud
python3 src/04_hyperparameter_optimization.py
```

### 使用裝飾器模式優化
```bash
cd credit_card_fraud
python3 src/05_optimization_with_decorator.py
```

### 集成學習（Ensemble）
```bash
cd credit_card_fraud
python3 src/06_ensemble_learning.py
```

## 實驗結果

### 單一模型比較（AUPRC 排序）

| 排名 | 模型 | AUPRC ⭐ | AUC-ROC | Precision | Recall | F1 |
|------|------|---------|---------|-----------|--------|-----|
| 1 🏆 | Random Forest | **0.8642** | 0.9529 | 0.9487 | 0.7551 | 0.8409 |
| 2 | XGBoost | 0.8554 | 0.9775 | 0.9286 | 0.7959 | 0.8571 |
| 3 | Logistic Regression | 0.7619 | 0.9729 | 0.0612 | 0.9082 | 0.1146 |
| 4 | LightGBM | 0.4443 | 0.8903 | 0.0550 | 0.8571 | 0.1034 |

### 集成學習結果

| 排名 | 方法 | AUPRC ⭐ | AUC-ROC | Precision | Recall | F1 |
|------|------|---------|---------|-----------|--------|-----|
| 1 🏆 | **Weighted Voting** | **0.8632** | 0.9862 | 0.8913 | 0.8367 | 0.8632 |
| 2 | Soft Voting | 0.8626 | 0.9863 | 0.9412 | 0.8163 | 0.8743 |
| 3 | Hard Voting | - | - | 0.9213 | 0.8367 | 0.8770 |
| 4 | Stacking | 0.6579 | 0.8584 | 0.7000 | 0.7143 | 0.7071 |

### 優化後 XGBoost vs 集成學習

| 模型 | AUPRC ⭐ | AUC-ROC | Precision | Recall |
|------|---------|---------|-----------|--------|
| 優化後 XGBoost | **0.8776** | 0.9847 | 0.8469 | 0.8469 |
| Weighted Voting | 0.8632 | 0.9862 | 0.8913 | 0.8367 |
| Soft Voting | 0.8626 | 0.9863 | 0.9412 | 0.8163 |

### 關鍵發現
1. **優化後 XGBoost 表現最佳**：AUPRC 0.8776（比原始提升 2.4%）
2. **集成學習提升 Precision**：Soft Voting 達到 94.12%
3. **模型間一致性高**：99.98%（說明模型學習到相似模式）
4. **Stacking 需要更多調參**：目前表現不如預期
5. **Weighted Voting 平衡最佳**：Precision 和 Recall 都保持良好

## Git 設置

數據文件已排除在 Git 追蹤之外。提交程式碼：

```bash
cd credit_card_fraud
git init
git add src/
git add README.md
git add requirements.txt
git add .gitignore
git commit -m "Initial commit: credit card fraud detection with modular architecture"
```

## 數據集資訊

- **交易筆數**: 284,807
- **詐欺筆數**: 492 (0.172%)
- **不平衡比例**: 578:1
- **特徵數量**: 29 (V1-V28 + Amount)
- **Time 特徵**: 已排除（避免時間洩漏）

## 參考文獻

- Dal Pozzolo, A. et al. (2015). Calibrating Probability with Undersampling for Unbalanced Classification.
- Dal Pozzolo, A. et al. (2014). Learned lessons in credit card fraud detection from a practitioner perspective.
- 數據集來源：https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## 未來改進方向

1. **特徵工程**: 創建時間窗口特徵、交易頻率特徵
2. **超參數優化**: 使用 GridSearchCV 或 Optuna
3. **Ensemble 方法**: 結合多個模型的預測結果
4. **深度學習**: 嘗試 Autoencoder 進行異常檢測
5. **線上學習**: 實現增量學習以適應數據分佈變化

---

*專案建立日期：2026-04-02*
*最後更新：2026-04-02*
