"""
XGBoost 模型
XGBoost Model - Gradient Boosting
"""
import numpy as np
from typing import Dict, Any
from xgboost import XGBClassifier

from .base import BaseModel


class XGBoostModel(BaseModel):
    """XGBoost 模型 - 使用 scale_pos_weight 處理不平衡數據"""
    
    def __init__(self,
                 n_estimators: int = 100,
                 max_depth: int = 6,
                 learning_rate: float = 0.1,
                 scale_pos_weight: float = 1.0,
                 random_state: int = 42,
                 use_gpu: bool = False,
                 early_stopping_rounds: int = None):
        """
        初始化 XGBoost 模型
        
        Args:
            n_estimators: 樹的數量
            max_depth: 樹的最大深度
            learning_rate: 學習率
            scale_pos_weight: 正負樣本權重比（處理不平衡）
            random_state: 隨機種子
            use_gpu: 是否使用 GPU
            early_stopping_rounds: 早停輪數
        """
        super().__init__(name="XGBoost")
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.scale_pos_weight = scale_pos_weight
        self.random_state = random_state
        self.use_gpu = use_gpu
        self.early_stopping_rounds = early_stopping_rounds
    
    def build_model(self) -> XGBClassifier:
        """建立 XGBoost 模型實例"""
        # 設定樹木提升器參數
        tree_method = 'hist'  # 快速訓練方法
        
        if self.use_gpu:
            tree_method = 'gpu_hist'
        
        return XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            scale_pos_weight=self.scale_pos_weight,
            random_state=self.random_state,
            tree_method=tree_method,
            eval_metric='aucpr',  # 使用 AUPRC 作為評估指標
            use_label_encoder=False
        )
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray = None, y_val: np.ndarray = None) -> 'XGBoostModel':
        """
        訓練模型（支援早停）
        """
        print(f"\n{'='*60}")
        print(f"訓練模型：{self.name}")
        print('='*60)
        
        self.model = self.build_model()
        
        # 如果有驗證集，使用早停
        if X_val is not None and y_val is not None and self.early_stopping_rounds:
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=self.early_stopping_rounds,
                verbose=False
            )
            print(f"最佳輪數：{self.model.best_iteration}")
        else:
            self.model.fit(X_train, y_train, verbose=False)
        
        self.is_fitted = True
        return self
    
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
        
        # 顯示特徵重要性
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
    
    def get_feature_importance(self) -> np.ndarray:
        """獲取特徵重要性"""
        if not self.is_fitted:
            return None
        return self.model.feature_importances_
