"""
邏輯迴歸模型
Logistic Regression Model
"""
import numpy as np
from typing import Dict, Any
from sklearn.linear_model import LogisticRegression

from .base import BaseModel


class LogisticRegressionModel(BaseModel):
    """邏輯迴歸模型 - 使用 class_weight 處理不平衡數據"""
    
    def __init__(self, 
                 max_iter: int = 1000,
                 class_weight: str = 'balanced',
                 random_state: int = 42,
                 C: float = 1.0):
        """
        初始化邏輯迴歸模型
        
        Args:
            max_iter: 最大迭代次數
            class_weight: 類別權重 ('balanced' 自動調整)
            random_state: 隨機種子
            C: 正則化參數
        """
        super().__init__(name="Logistic Regression")
        self.max_iter = max_iter
        self.class_weight = class_weight
        self.random_state = random_state
        self.C = C
    
    def build_model(self) -> LogisticRegression:
        """建立邏輯迴歸模型實例"""
        return LogisticRegression(
            max_iter=self.max_iter,
            class_weight=self.class_weight,
            random_state=self.random_state,
            C=self.C,
            solver='lbfgs'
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
        
        return {
            'model_name': self.name,
            'model': self.model,
            'y_pred': y_pred,
            'y_proba': y_proba,
            **metrics
        }
