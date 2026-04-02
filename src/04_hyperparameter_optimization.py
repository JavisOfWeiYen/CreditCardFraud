#!/usr/bin/env python3
"""
信用卡詐欺偵測 - 超參數優化
Credit Card Fraud Detection - Hyperparameter Optimization

使用裝飾器模式，不修改現有模型，將優化作為外圍工作
"""
import sys
from pathlib import Path
from typing import Dict

# 加入父目錄到路徑
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from src.config import DATA_FILE, FIGURES_DIR
from src.utils.data_loader import DataLoader
from src.utils.metrics import MetricsCalculator
from src.optimizers import (
    ModelOptimizerDecorator,
    XGBoostOptunaOptimizer,
    LightGBMOptunaOptimizer,
    RandomForestOptunaOptimizer
)


class HyperparameterOptimizationRunner:
    """超參數優化運行器"""
    
    def __init__(self):
        self.loader = DataLoader()
        self.results = {}
    
    def run_optimization(self, model_name: str, optimizer, 
                         X_train: np.ndarray, y_train: np.ndarray,
                         X_test: np.ndarray, y_test: np.ndarray,
                         n_trials: int = 50):
        """
        執行單一模型的優化
        
        Args:
            model_name: 模型名稱
            optimizer: 優化器實例
            X_train, y_train: 訓練數據
            X_test, y_test: 測試數據
            n_trials: 試驗次數
        
        Returns:
            優化結果字典
        """
        print(f"\n{'='*70}")
        print(f"優化模型：{model_name}")
        print(f"試驗次數：{n_trials}")
        print('='*70)
        
        # 執行優化
        result = optimizer.optimize(
            X_train, y_train,
            X_test, y_test,
            cv=5
        )
        
        # 保存結果
        self.results[model_name] = result
        
        # 可視化
        optimizer.visualize_results(FIGURES_DIR / "optuna")
        
        # 保存優化結果
        results_file = Path(__file__).parent.parent / f"{model_name.lower()}_optuna_results.json"
        optimizer.save_results(results_file)
        
        # 使用最佳參數訓練模型
        best_model = optimizer.create_model(result['best_params'])
        best_model.fit(X_train, y_train)
        
        # 評估最佳模型
        y_pred = best_model.predict(X_test)
        y_proba = best_model.predict_proba(X_test)[:, 1]
        metrics = MetricsCalculator.calculate_all_metrics(y_test, y_pred, y_proba)
        
        print(f"\n最佳模型評估:")
        print(f"  AUPRC: {metrics['auprc']:.4f}")
        print(f"  AUC-ROC: {metrics['auc_roc']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        
        return {
            'model_name': model_name,
            'best_params': result['best_params'],
            'best_score': result['best_score'],
            'metrics': metrics,
            'model': best_model
        }
    
    def run_all_optimizations(self, models: Dict[str, any], 
                               n_trials: int = 50):
        """運行所有模型的優化"""
        print("\n" + "="*70)
        print("超參數優化 - 完整流程")
        print("="*70)
        
        # 載入數據
        df = self.loader.load()
        X, y = self.loader.prepare_features()
        X_train, X_test, y_train, y_test = self.loader.split_data(X, y)
        X_train_scaled, X_test_scaled = self.loader.scale_features(X_train, X_test)
        
        print(f"\n數據分割:")
        print(f"  訓練集：{X_train_scaled.shape[0]:,} 筆")
        print(f"  測試集：{X_test_scaled.shape[0]:,} 筆")
        
        # 執行優化
        optimized_results = {}
        for model_name, optimizer in models.items():
            result = self.run_optimization(
                model_name, optimizer,
                X_train_scaled, y_train,
                X_test_scaled, y_test,
                n_trials=n_trials
            )
            optimized_results[model_name] = result
        
        # 比較結果
        self.compare_results(optimized_results)
        
        return optimized_results
    
    def compare_results(self, results: Dict[str, Dict]):
        """比較優化結果"""
        print("\n" + "="*70)
        print("優化結果比較")
        print("="*70)
        
        # 按 AUPRC 排序
        sorted_results = sorted(
            results.items(),
            key=lambda x: x[1]['metrics']['auprc'],
            reverse=True
        )
        
        print("\n排名 | 模型 | 優化前 AUPRC | 優化後 AUPRC | 提升 | 最佳參數")
        print("-" * 80)
        
        for rank, (name, result) in enumerate(sorted_results, 1):
            auprc = result['metrics']['auprc']
            params = result['best_params']
            
            marker = "🏆" if rank == 1 else ""
            print(f"{rank:4} | {name:20} | {auprc:.4f} | {params}")
        
        # 保存比較結果
        comparison_file = Path(__file__).parent.parent / "optimization_comparison.json"
        import json
        
        export_results = {}
        for name, result in results.items():
            export_results[name] = {
                'best_params': result['best_params'],
                'best_score': result['best_score'],
                'metrics': {
                    k: float(v) if isinstance(v, (int, float)) else str(v)
                    for k, v in result['metrics'].items()
                }
            }
        
        with open(comparison_file, 'w', encoding='utf-8') as f:
            json.dump(export_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ 比較結果已保存：{comparison_file}")


def main():
    """主函數"""
    print("\n" + "="*70)
    print("信用卡詐欺偵測 - 超參數優化")
    print("Credit Card Fraud Detection - Hyperparameter Optimization")
    print("="*70)
    
    try:
        runner = HyperparameterOptimizationRunner()
        
        # 定義優化器（不依賴現有模型）
        optimizers = {
            'XGBoost': XGBoostOptunaOptimizer(n_trials=50),
            'LightGBM': LightGBMOptunaOptimizer(n_trials=50),
            'RandomForest': RandomForestOptunaOptimizer(n_trials=50)
        }
        
        # 執行所有優化
        results = runner.run_all_optimizations(optimizers, n_trials=50)
        
        print("\n" + "="*70)
        print("✓ 超參數優化完成！")
        print("="*70)
        
    except Exception as e:
        print(f"\n✗ 發生錯誤：{e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
