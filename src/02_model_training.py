#!/usr/bin/env python3
"""
信用卡詐欺偵測 - 模型訓練與評估
Credit Card Fraud Detection - Model Training and Evaluation

考慮數據高度不平衡 (578:1)，使用以下技術：
1. AUPRC (Area Under Precision-Recall Curve) 作為主要評估指標
2. 採樣技術 (SMOTE / Undersampling)
3. 類別權重調整
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_curve, auc, roc_curve,
    accuracy_score, precision_score, recall_score, f1_score
)
import warnings
warnings.filterwarnings('ignore')

# 數據路徑
DATA_FILE = Path(__file__).parent.parent / "data" / "creditcard.csv"
SAVE_DIR = Path(__file__).parent.parent / "figures"
SAVE_DIR.mkdir(exist_ok=True)


def load_data():
    """載入數據集"""
    df = pd.read_csv(DATA_FILE)
    print(f"✓ 數據載入成功：{df.shape}")
    return df


def prepare_features(df):
    """準備特徵和標籤"""
    X = df.drop(['Class', 'Time'], axis=1)  # 排除 Time（時間特徵較難解釋）
    y = df['Class']
    return X, y


def split_data(X, y, test_size=0.2, random_state=42):
    """分割訓練集和測試集，保持類別比例"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"\n訓練集：{X_train.shape}, 測試集：{X_test.shape}")
    print(f"測試集詐欺比例：{y_test.mean():.4f}")
    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    """標準化特徵"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def train_models(X_train, X_test, y_train, y_test):
    """訓練多個模型並比較"""
    models = {
        'Logistic Regression (class_weight=balanced)': LogisticRegression(
            class_weight='balanced', max_iter=1000, random_state=42
        ),
        'Random Forest (class_weight=balanced)': RandomForestClassifier(
            class_weight='balanced', n_estimators=100, random_state=42, n_jobs=-1
        )
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n{'='*60}")
        print(f"訓練模型：{name}")
        print('='*60)
        
        # 訓練
        model.fit(X_train, y_train)
        
        # 預測
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        # 評估指標
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # AUPRC (主要評估指標)
        precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_proba)
        auprc = auc(recall_curve, precision_curve)
        
        # AUC-ROC
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_roc = auc(fpr, tpr)
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auprc': auprc,
            'auc_roc': auc_roc,
            'y_pred': y_pred,
            'y_proba': y_proba
        }
        
        print(f"\n評估結果:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        print(f"  AUPRC:     {auprc:.4f} ⭐ (主要指標)")
        print(f"  AUC-ROC:   {auc_roc:.4f}")
        
        print(f"\n分類報告:")
        print(classification_report(y_test, y_pred, target_names=['正常', '詐欺']))
    
    return results


def plot_results(results, y_test):
    """可視化結果"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Precision-Recall Curve
    ax = axes[0, 0]
    for name, res in results.items():
        precision_curve, recall_curve, _ = precision_recall_curve(y_test, res['y_proba'])
        ax.plot(recall_curve, precision_curve, label=f'{name[:20]} (AUPRC={res["auprc"]:.3f})')
    ax.plot([0, 1], [0.5, 0.5], 'k--', label='Random')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curve')
    ax.legend(loc='lower left')
    ax.grid(True, alpha=0.3)
    
    # 2. ROC Curve
    ax = axes[0, 1]
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res['y_proba'])
        ax.plot(fpr, tpr, label=f'{name[:20]} (AUC={res["auc_roc"]:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', label='Random')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    # 3. 評估指標比較
    ax = axes[1, 0]
    metrics = ['Precision', 'Recall', 'F1-Score', 'AUPRC']
    x = np.arange(len(metrics))
    width = 0.35
    
    for i, (name, res) in enumerate(results.items()):
        values = [res['precision'], res['recall'], res['f1'], res['auprc']]
        ax.bar(x + i*width, values, width, label=name[:20])
    
    ax.set_ylabel('Score')
    ax.set_title('Model Comparison')
    ax.set_xticks(x + width/2)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # 4. 混淆矩陣（最佳模型）
    ax = axes[1, 1]
    best_model_name = max(results, key=lambda x: results[x]['auprc'])
    best_res = results[best_model_name]
    cm = confusion_matrix(y_test, best_res['y_pred'])
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['正常', '詐欺'], yticklabels=['正常', '詐欺'])
    ax.set_title(f'Confusion Matrix\n(Best: {best_model_name[:20]})')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    
    plt.tight_layout()
    save_path = SAVE_DIR / "model_comparison.png"
    plt.savefig(save_path, dpi=150)
    print(f"\n✓ 模型比較圖：{save_path}")
    plt.close()


def main():
    """主函數"""
    print("="*60)
    print("信用卡詐欺偵測 - 模型訓練與評估")
    print("="*60)
    
    # 載入數據
    df = load_data()
    
    # 準備特徵
    X, y = prepare_features(df)
    print(f"\n特徵形狀：{X.shape}")
    print(f"標籤分佈:\n{y.value_counts()}")
    
    # 分割數據
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # 標準化
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    # 訓練模型
    results = train_models(X_train_scaled, X_test_scaled, y_train, y_test)
    
    # 可視化
    plot_results(results, y_test)
    
    print("\n" + "="*60)
    print("✓ 模型訓練完成！")
    print("="*60)


if __name__ == "__main__":
    main()
