#!/usr/bin/env python3
"""
信用卡詐欺偵測 - 完整實驗運行
Credit Card Fraud Detection - Full Experiment Runner

整合所有模型和採樣方法，進行系統性實驗
"""
import sys
from pathlib import Path
from typing import Dict, List
import json
import numpy as np
from sklearn.model_selection import train_test_split

# 加入父目錄到路徑
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import DATA_FILE, FIGURES_DIR
from src.utils.data_loader import DataLoader
from src.utils.visualizer import Visualizer
from src.utils.metrics import MetricsCalculator
from src.models.logistic_regression import LogisticRegressionModel
from src.models.random_forest import RandomForestModel
from src.models.xgboost import XGBoostModel
from src.models.lightgbm import LightGBMModel
from src.models.sampling import SamplingFactory


class ExperimentRunner:
    """實驗運行器 - 管理完整的實驗流程"""
    
    def __init__(self):
        self.results = {}
        self.visualizer = Visualizer()
        self.loader = DataLoader()
    
    def run_single_experiment(self, model, X_train: np.ndarray, y_train: np.ndarray,
                              X_test: np.ndarray, y_test: np.ndarray,
                              use_sampling: bool = False,
                              sampler_type: str = None) -> Dict:
        """運行單一實驗"""
        from sklearn.model_selection import train_test_split
        
        # 如果需要採樣
        if use_sampling and sampler_type:
            print(f"\n應用採樣方法：{sampler_type}")
            sampler = SamplingFactory.create(sampler_type)
            X_train, y_train = sampler.sample(X_train, y_train)
            print(f"  採樣後訓練集大小：{X_train.shape[0]}")
        
        # 訓練模型
        model.train(X_train, y_train)
        
        # 評估模型
        metrics = model.evaluate(X_test, y_test)
        
        return metrics
    
    def run_all_experiments(self, use_sampling: bool = False) -> Dict[str, Dict]:
        """運行所有實驗"""
        print("\n" + "="*60)
        print("步驟 2: 模型訓練與評估")
        print("="*60)
        
        # 載入數據
        df = self.loader.load()
        
        # 準備特徵
        X, y = self.loader.prepare_features()
        
        # 分割數據（保留一部分作為驗證集）
        X_temp, X_test, y_temp, y_test = self.loader.split_data(X, y, stratify=True)
        
        # 再分割一次得到驗證集（用於早停）
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=0.167,  # 0.167 * 0.8 ≈ 0.133，總共約 13.3% 作為驗證集
            random_state=42,
            stratify=y_temp
        )
        
        print(f"\n數據分割:")
        print(f"  訓練集：{X_train.shape[0]:,} 筆")
        print(f"  驗證集：{X_val.shape[0]:,} 筆")
        print(f"  測試集：{X_test.shape[0]:,} 筆")
        
        # 標準化
        X_train_scaled, X_test_scaled = self.loader.scale_features(X_train, X_test)
        X_val_scaled = self.loader.scaler.transform(X_val)
        
        # 定義模型列表
        models = [
            LogisticRegressionModel(),
            RandomForestModel(n_estimators=100),
            XGBoostModel(n_estimators=100, early_stopping_rounds=10),
            LightGBMModel(n_estimators=100, early_stopping_rounds=10)
        ]
        
        # 運行實驗
        results = {}
        for model in models:
            metrics = self.run_single_experiment(
                model,
                X_train_scaled, y_train,
                X_test_scaled, y_test,
                use_sampling=use_sampling,
                sampler_type='smote' if use_sampling else None
            )
            results[model.name] = metrics
        
        return results
    
    def compare_results(self, results: Dict[str, Dict]):
        """比較實驗結果"""
        print("\n" + "="*60)
        print("實驗結果比較")
        print("="*60)
        
        # 按 AUPRC 排序
        sorted_results = sorted(
            results.items(),
            key=lambda x: x[1].get('auprc', 0),
            reverse=True
        )
        
        print("\n排名 | 模型 | AUPRC | AUC-ROC | Precision | Recall | F1")
        print("-" * 70)
        
        for rank, (name, metrics) in enumerate(sorted_results, 1):
            auprc = metrics.get('auprc', 0)
            auc_roc = metrics.get('auc_roc', 0)
            precision = metrics.get('precision', 0)
            recall = metrics.get('recall', 0)
            f1 = metrics.get('f1', 0)
            
            marker = "🏆" if rank == 1 else ""
            print(f"{rank:4} | {name[:20]:20} | {auprc:.4f} | {auc_roc:.4f} | {precision:.4f} | {recall:.4f} | {f1:.4f} {marker}")
        
        # 生成比較圖表
        self.visualizer.plot_model_comparison(results)
        
        # 保存結果
        self.save_results(results)
        
        return sorted_results[0]  # 返回最佳模型
    
    def save_results(self, results: Dict[str, Dict]):
        """保存實驗結果"""
        # 保存為 JSON（只保存數值）
        export_results = {}
        for name, metrics in results.items():
            export_results[name] = {
                k: float(v) if isinstance(v, (int, float)) else str(v)
                for k, v in metrics.items()
                if k not in ['model', 'y_pred', 'y_proba']
            }
        
        results_file = Path(__file__).parent.parent / "experiment_results.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(export_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ 實驗結果已保存：{results_file}")
    
    def run_full_pipeline(self, use_sampling: bool = False):
        """運行完整流程"""
        # 步驟 1: EDA
        print("\n" + "="*60)
        print("步驟 1: 數據探索分析 (EDA)")
        print("="*60)
        
        df = self.loader.load()
        
        # 基本資訊
        class_info = self.loader.get_class_info()
        print(f"\n數據概況:")
        print(f"  總樣本數：{class_info['total_samples']:,}")
        print(f"  正常交易：{class_info['normal_samples']:,}")
        print(f"  詐欺交易：{class_info['fraud_samples']:,}")
        print(f"  詐欺比例：{class_info['fraud_ratio']*100:.2f}%")
        print(f"  不平衡比例：{class_info['imbalance_ratio']:.0f}:1")
        
        # 可視化
        print("\n生成可視化圖表...")
        self.visualizer.plot_class_distribution(df)
        self.visualizer.plot_amount_distribution(df)
        self.visualizer.plot_hour_distribution(df)
        self.visualizer.plot_correlation_heatmap(df)
        
        # 步驟 2: 實驗
        results = self.run_all_experiments(use_sampling=use_sampling)
        
        # 步驟 3: 比較
        best_model = self.compare_results(results)
        
        print("\n" + "="*60)
        print("✓ 實驗完成！")
        print("="*60)
        
        return results, best_model


def main():
    """主函數"""
    print("\n" + "="*60)
    print("信用卡詐欺偵測系統 - 完整實驗")
    print("Credit Card Fraud Detection - Full Experiment")
    print("="*60)
    
    try:
        runner = ExperimentRunner()
        
        # 運行完整流程（不使用採樣）
        results, best_model = runner.run_full_pipeline(use_sampling=False)
        
        # 可以取消註解來嘗試使用 SMOTE 採樣
        # print("\n" + "="*60)
        # print("嘗試使用 SMOTE 採樣")
        # print("="*60)
        # results_smote, best_model_smote = runner.run_full_pipeline(use_sampling=True)
        
    except Exception as e:
        print(f"\n✗ 發生錯誤：{e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
