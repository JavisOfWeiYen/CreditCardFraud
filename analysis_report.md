# 信用卡詐欺偵測分析報告

## 執行摘要

本專案針對高度不平衡的信用卡詐欺數據集（578:1）進行分析與建模，採用 AUPRC 作為主要評估指標。

---

## 數據概況

| 項目 | 數值 |
|------|------|
| 總交易筆數 | 284,807 |
| 正常交易 | 284,315 (99.83%) |
| 詐欺交易 | 492 (0.17%) |
| 不平衡比例 | 578:1 |
| 特徵數量 | 29 (V1-V28 + Amount) |

**關鍵挑戰**: 數據高度不平衡，傳統準確率指標不具意義。

---

## 模型比較結果

### 1. Logistic Regression (class_weight=balanced)

| 指標 | 數值 |
|------|------|
| Accuracy | 0.9745 |
| Precision | 0.0586 |
| Recall | 0.9184 |
| F1-Score | 0.1101 |
| **AUPRC** | **0.7633** ⭐ |
| AUC-ROC | 0.9714 |

**分析**: 高召回率 (91.84%) 但精確度低 (5.86%)，會產生大量誤報。

### 2. Random Forest (class_weight=balanced)

| 指標 | 數值 |
|------|------|
| Accuracy | 0.9995 |
| Precision | 0.9610 |
| Recall | 0.7551 |
| F1-Score | 0.8457 |
| **AUPRC** | **0.8569** ⭐ |
| AUC-ROC | 0.9580 |

**分析**: 在精確度和召回率之間取得良好平衡，**最佳模型**。

---

## 關鍵發現

1. **Random Forest 表現最佳**: AUPRC 0.8569，精確度 96.1%，召回率 75.5%
2. **誤報率**: 每檢測出 100 筆詐欺，約有 4 筆誤報
3. **漏報率**: 約 24.5% 的詐欺交易未被檢測到

---

## 建議

### 短期改進
1. **調整決策閾值**: 根據業務成本調整分類閾值
2. **特徵工程**: 探索額外的時間和金額特徵
3. **集成學習**: 結合多個模型的預測結果

### 長期改進
1. **SMOTE 過採樣**: 平衡訓練數據的類別分佈
2. **深度學習**: 嘗試神經網絡模型
3. **即時偵測**: 部署流式處理架構

---

## 參考文獻

- Dal Pozzolo, A. et al. (2015). Calibrating Probability with Undersampling for Unbalanced Classification.
- Dal Pozzolo, A. et al. (2014). Learned lessons in credit card fraud detection from a practitioner perspective.
- 數據集來源：https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

---

*報告生成日期：2026-04-02*
