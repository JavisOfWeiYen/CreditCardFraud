#!/usr/bin/env python3
"""
信用卡詐欺偵測 - 集成學習
Credit Card Fraud Detection - Ensemble Learning

結合多個模型進行投票表決，提升整體性能
"""
import sys
from pathlib import Path
from typing import Dict, List

# 加入父目錄到路徑
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.config import DATA_FILE, FIGURES_DIR
from src.utils.data_loader import DataLoader
from src.utils.metrics import MetricsCalculator
from src.models.ensemble import EnsembleModel, StackingEnsembleModel, WeightedVotingEnsemble


class EnsembleLearningRunner:
    """集成學習運行器"""
    
    def __init__(self):
        self.loader = DataLoader()
        self.results = {}
    
    def prepare_data(self):
        """準備數據"""
        df = self.loader.load()
        X, y = self.loader.prepare_features()
        X_train, X_test, y_train, y_test = self.loader.split_data(X, y)
        X_train_scaled, X_test_scaled = self.loader.scale_features(X_train, X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def create_individual_models(self):
        """創建個別模型（使用最佳參數）"""
        models = {
            'XGBoost': XGBClassifier(
                n_estimators=489,
                max_depth=6,
                learning_rate=0.0801,
                subsample=0.6443,
                colsample_bytree=0.6966,
                gamma=3.6636,
                reg_alpha=0.000127,
                reg_lambda=0.1166,
                scale_pos_weight=279.7,
                random_state=42,
                use_label_encoder=False,
                eval_metric='aucpr'
            ),
            'RandomForest': RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features='sqrt',
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            ),
            'LightGBM': LGBMClassifier(
                n_estimators=300,
                max_depth=10,
                learning_rate=0.05,
                num_leaves=50,
                subsample=0.7,
                colsample_bytree=0.7,
                random_state=42,
                verbose=-1,
                metric='aucpr'
            )
        }
        
        return models
    
    def run_voting_ensemble(self, X_train, X_test, y_train, y_test, 
                           voting_type: str = 'soft'):
        """運行投票集成"""
        print(f"\n{'='*70}")
        print(f"投票集成學習 ({voting_type} voting)")
        print('='*70)
        
        # 創建模型
        models = self.create_individual_models()
        model_list = [(name, model) for name, model in models.items()]
        
        # 建立集成模型
        ensemble = EnsembleModel(
            models=model_list,
            voting=voting_type,
            name=f"VotingEnsemble_{voting_type}"
        )
        
        # 訓練
        ensemble.train(X_train, y_train)
        
        # 評估
        result = ensemble.evaluate(X_test, y_test)
        
        return result
    
    def run_weighted_voting(self, X_train, X_test, y_train, y_test):
        """運行加權投票集成"""
        print(f"\n{'='*70}")
        print("加權投票集成學習")
        print('='*70)
        
        # 創建模型
        models = self.create_individual_models()
        model_list = [(name, model) for name, model in models.items()]
        
        # 根據預期性能分配權重
        weights = [0.5, 0.3, 0.2]  # XGBoost 權重最高
        
        # 建立加權投票模型
        ensemble = WeightedVotingEnsemble(
            models=model_list,
            weights=weights,
            name="WeightedVotingEnsemble"
        )
        
        # 訓練
        ensemble.train(X_train, y_train)
        
        # 評估
        result = ensemble.evaluate(X_test, y_test)
        
        return result
    
    def run_stacking_ensemble(self, X_train, X_test, y_train, y_test):
        """運行 Stacking 集成"""
        print(f"\n{'='*70}")
        print("Stacking 集成學習")
        print('='*70)
        
        # 基礎模型
        base_models = [
            ('xgboost', XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                scale_pos_weight=300,
                random_state=42,
                use_label_encoder=False,
                eval_metric='aucpr'
            )),
            ('rf', RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            )),
            ('lgbm', LGBMClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                num_leaves=31,
                verbose=-1,
                random_state=42
            ))
        ]
        
        # 元模型
        meta_model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )
        
        # 建立 Stacking 模型
        ensemble = StackingEnsembleModel(
            base_models=base_models,
            meta_model=meta_model,
            cv=5,
            name="StackingEnsemble"
        )
        
        # 訓練
        ensemble.train(X_train, y_train)
        
        # 評估
        result = ensemble.evaluate(X_test, y_test)
        
        return result
    
    def compare_all_methods(self):
        """比較所有方法"""
        print("\n" + "="*70)
        print("集成學習 - 完整比較")
        print("="*70)
        
        # 準備數據
        X_train, X_test, y_train, y_test = self.prepare_data()
        
        # 運行所有集成方法
        results = {}
        
        # 1. Soft Voting
        results['Soft Voting'] = self.run_voting_ensemble(
            X_train, X_test, y_train, y_test, voting_type='soft'
        )
        
        # 2. Hard Voting
        results['Hard Voting'] = self.run_voting_ensemble(
            X_train, X_test, y_train, y_test, voting_type='hard'
        )
        
        # 3. Weighted Voting
        results['Weighted Voting'] = self.run_weighted_voting(
            X_train, X_test, y_train, y_test
        )
        
        # 4. Stacking
        results['Stacking'] = self.run_stacking_ensemble(
            X_train, X_test, y_train, y_test
        )
        
        # 比較結果
        self.display_comparison(results)
        
        return results
    
    def display_comparison(self, results: Dict[str, Dict]):
        """顯示比較結果"""
        print("\n" + "="*70)
        print("所有方法比較")
        print("="*70)
        
        # 按 AUPRC 排序
        sorted_results = sorted(
            results.items(),
            key=lambda x: x[1].get('auprc', 0),
            reverse=True
        )
        
        print("\n排名 | 方法 | AUPRC ⭐ | AUC-ROC | Precision | Recall | F1")
        print("-" * 75)
        
        for rank, (name, result) in enumerate(sorted_results, 1):
            auprc = result.get('auprc', 0)
            auc_roc = result.get('auc_roc', 0)
            precision = result.get('precision', 0)
            recall = result.get('recall', 0)
            f1 = result.get('f1', 0)
            
            marker = "🏆" if rank == 1 else ""
            print(f"{rank:4} | {name:15} | {auprc:.4f} | {auc_roc:.4f} | {precision:.4f} | {recall:.4f} | {f1:.4f} {marker}")
        
        # 保存結果
        self.save_results(results)
    
    def save_results(self, results: Dict[str, Dict]):
        """保存結果"""
        import json
        
        export_results = {}
        for name, result in results.items():
            export_results[name] = {
                'auprc': float(result.get('auprc', 0)),
                'auc_roc': float(result.get('auc_roc', 0)),
                'precision': float(result.get('precision', 0)),
                'recall': float(result.get('recall', 0)),
                'f1': float(result.get('f1', 0)),
                'accuracy': float(result.get('accuracy', 0))
            }
        
        results_file = Path(__file__).parent.parent / "ensemble_results.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(export_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ 結果已保存：{results_file}")


def main():
    """主函數"""
    print("\n" + "="*70)
    print("信用卡詐欺偵測 - 集成學習")
    print("Credit Card Fraud Detection - Ensemble Learning")
    print("="*70)
    
    try:
        runner = EnsembleLearningRunner()
        results = runner.compare_all_methods()
        
        print("\n" + "="*70)
        print("✓ 集成學習完成！")
        print("="*70)
        
    except Exception as e:
        print(f"\n✗ 發生錯誤：{e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
