"""
模型基礎類別 (Abstract Base Class)
Base Model Class - 使用 Strategy Pattern
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class BaseModel(ABC, BaseEstimator):
    """模型基礎類別 - 定義所有模型必須實作的介面"""
    
    def __init__(self, name: str = None):
        """初始化模型"""
        self.name = name or self.__class__.__name__
        self.model = None
        self.is_fitted = False
    
    @abstractmethod
    def build_model(self) -> BaseEstimator:
        """
        建立模型實例
        必須由子類別實作
        """
        pass
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> 'BaseModel':
        """
        訓練模型
        使用 Template Method Pattern
        """
        print(f"\n{'='*60}")
        print(f"訓練模型：{self.name}")
        print('='*60)
        
        # 建立模型
        self.model = self.build_model()
        
        # 訓練
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """預測類別"""
        if not self.is_fitted:
            raise RuntimeError("模型尚未訓練，請先呼叫 train()")
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """預測機率"""
        if not self.is_fitted:
            raise RuntimeError("模型尚未訓練，請先呼叫 train()")
        return self.model.predict_proba(X)
    
    def get_feature_importance(self) -> Optional[np.ndarray]:
        """獲取特徵重要性（如果模型支援）"""
        if not self.is_fitted:
            return None
        
        if hasattr(self.model, 'feature_importances_'):
            return self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            return np.abs(self.model.coef_[0])
        else:
            return None
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """
        評估模型（使用 MetricsCalculator）
        由子類別實作具體評估邏輯
        """
        from ..utils.metrics import MetricsCalculator
        
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)[:, 1] if self.predict_proba(X_test).shape[1] > 1 else self.predict_proba(X_test)
        
        metrics = MetricsCalculator.calculate_all_metrics(y_test, y_pred, y_proba)
        
        return {
            'model_name': self.name,
            'model': self.model,
            'y_pred': y_pred,
            'y_proba': y_proba,
            **metrics
        }
    
    def __str__(self) -> str:
        return self.name
