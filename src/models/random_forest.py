"""
隨機森林模型
Random Forest Model
"""
import numpy as np
from typing import Dict, Any
from sklearn.ensemble import RandomForestClassifier

from .base import BaseModel


class RandomForestModel(BaseModel):
    """隨機森林模型 - 使用 class_weight 處理不平衡數據"""
    
    def __init__(self,
                 n_estimators: int = 100,
                 class_weight: str = 'balanced',
                 random_state: int = 42,
                 max_depth: int = None,
                 min_samples_split: int = 2,
                 min_samples_leaf: int = 1,
                 n_jobs: int = -1):
        """
        初始化隨機森林模型
        
        Args:
            n_estimators: 樹的數量
            class_weight: 類別權重 ('balanced' 自動調整)
            random_state: 隨機種子
            max_depth: 樹的最大深度
            min_samples_split: 內部節點再分割所需的最小樣本數
            min_samples_leaf: 葉節點所需的最小樣本數
            n_jobs: 平行處理數 (-1 使用所有 CPU)
        """
        super().__init__(name="Random Forest")
        self.n_estimators = n_estimators
        self.class_weight = class_weight
        self.random_state = random_state
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.n_jobs = n_jobs
    
    def build_model(self) -> RandomForestClassifier:
        """建立隨機森林模型實例"""
        return RandomForestClassifier(
            n_estimators=self.n_estimators,
            class_weight=self.class_weight,
            random_state=self.random_state,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            n_jobs=self.n_jobs
        )
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """評估模型"""
        from ..utils.metrics import MetricsCalculator
        
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)[:, 1]
        
        metrics = MetricsCalculator.calculate_all_metrics(y_test, y_pred, y_proba)
        
        # 打印評估結果
        print(f"\n評估結果:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1']:.4f}")
        print(f"  AUPRC:     {metrics['auprc']:.4f} ⭐ (主要指標)")
        print(f"  AUC-ROC:   {metrics['auc_roc']:.4f}")
        
        print(f"\n分類報告:")
        print(MetricsCalculator.get_classification_report(y_test, y_pred))
        
        # 顯示特徵重要性（前 10 個）
        importance = self.get_feature_importance()
        if importance is not None:
            top_indices = np.argsort(importance)[::-1][:10]
            print(f"\nTop 10 重要特徵:")
            for i in top_indices:
                print(f"  Feature {i}: {importance[i]:.4f}")
        
        return {
            'model_name': self.name,
            'model': self.model,
            'y_pred': y_pred,
            'y_proba': y_proba,
            **metrics
        }
