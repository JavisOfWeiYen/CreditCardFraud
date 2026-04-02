#!/usr/bin/env python3
"""
信用卡詐欺偵測 - 使用裝飾器模式的超參數優化
Credit Card Fraud Detection - Hyperparameter Optimization with Decorator Pattern

展示如何使用 ModelOptimizerDecorator 為現有模型添加優化功能
"""
import sys
from pathlib import Path

# 加入父目錄到路徑
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from src.utils.data_loader import DataLoader
from src.utils.metrics import MetricsCalculator
from src.models.xgboost import XGBoostModel
from src.optimizers import ModelOptimizerDecorator, XGBoostOptunaOptimizer


def main():
    """使用裝飾器模式優化現有模型"""
    
    print("\n" + "="*70)
    print("使用裝飾器模式優化現有模型")
    print("="*70)
    
    # 步驟 1: 載入數據
    print("\n步驟 1: 載入數據")
    loader = DataLoader()
    df = loader.load()
    X, y = loader.prepare_features()
    X_train, X_test, y_train, y_test = loader.split_data(X, y)
    X_train_scaled, X_test_scaled = loader.scale_features(X_train, X_test)
    
    print(f"  訓練集：{X_train_scaled.shape[0]:,} 筆")
    print(f"  測試集：{X_test_scaled.shape[0]:,} 筆")
    
    # 步驟 2: 建立現有模型
    print("\n步驟 2: 建立現有模型")
    original_model = XGBoostModel(n_estimators=100)
    print(f"  模型類型：{original_model.name}")
    print(f"  預設參數：n_estimators=100")
    
    # 步驟 3: 建立優化器（外圍工作）
    print("\n步驟 3: 建立優化器")
    optimizer = XGBoostOptunaOptimizer(n_trials=30)
    
    # 步驟 4: 使用裝飾器包裝模型
    print("\n步驟 4: 使用裝飾器包裝模型")
    decorated_model = ModelOptimizerDecorator(original_model, optimizer)
    
    # 步驟 5: 執行優化（不修改原模型）
    print("\n步驟 5: 執行超參數優化")
    optimization_result = decorated_model.optimize(
        X_train_scaled, y_train,
        X_test_scaled, y_test,
        cv=5
    )
    
    # 步驟 6: 獲取最佳模型
    print("\n步驟 6: 獲取最佳模型")
    best_model = decorated_model.get_best_model(X_train_scaled, y_train)
    
    # 步驟 7: 評估最佳模型
    print("\n步驟 7: 評估最佳模型")
    y_pred = best_model.predict(X_test_scaled)
    y_proba = best_model.predict_proba(X_test_scaled)[:, 1]
    
    metrics = MetricsCalculator.calculate_all_metrics(y_test, y_pred, y_proba)
    
    print(f"\n{'='*70}")
    print("優化結果")
    print(f"{'='*70}")
    print(f"  最佳參數:")
    for param, value in optimization_result['best_params'].items():
        print(f"    {param}: {value}")
    
    print(f"\n  評估指標:")
    print(f"    AUPRC: {metrics['auprc']:.4f} ⭐")
    print(f"    AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"    Precision: {metrics['precision']:.4f}")
    print(f"    Recall: {metrics['recall']:.4f}")
    print(f"    F1-Score: {metrics['f1']:.4f}")
    
    print(f"\n{'='*70}")
    print("✓ 裝飾器模式優化完成！")
    print(f"{'='*70}")
    print("\n設計優勢:")
    print("  ✓ 不修改現有模型代碼")
    print("  ✓ 優化邏輯與模型邏輯分離")
    print("  ✓ 可靈活組合不同優化器")
    print("  ✓ 符合開閉原則 (Open-Closed Principle)")


if __name__ == "__main__":
    main()
