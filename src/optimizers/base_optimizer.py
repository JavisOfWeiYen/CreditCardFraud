"""
超參數優化器基礎類別
Hyperparameter Optimizer Base Class - 使用 Adapter Pattern
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Callable
import numpy as np
from pathlib import Path


class BaseOptimizer(ABC):
    """優化器基礎類別 - 不依賴任何特定模型"""
    
    def __init__(self, model_factory: Callable, n_trials: int = 50, 
                 timeout: Optional[int] = None, study_name: str = None):
        """
        初始化優化器
        
        Args:
            model_factory: 模型工廠函數，接收參數字典回傳模型實例
            n_trials: 優化試驗次數
            timeout: 超時時間（秒）
            study_name: 研究名稱
        """
        self.model_factory = model_factory
        self.n_trials = n_trials
        self.timeout = timeout
        self.study_name = study_name or self.__class__.__name__
        self.best_params = None
        self.best_score = None
        self.history = []
    
    @abstractmethod
    def optimize(self, X_train: np.ndarray, y_train: np.ndarray,
                 X_test: np.ndarray, y_test: np.ndarray,
                 cv: int = 5) -> Dict[str, Any]:
        """
        執行優化
        
        Args:
            X_train, y_train: 訓練數據
            X_test, y_test: 測試數據
            cv: 交叉驗證折數
        
        Returns:
            包含最佳參數和分數的字典
        """
        pass
    
    @abstractmethod
    def get_param_space(self) -> Dict[str, Any]:
        """獲取參數搜索空間"""
        pass
    
    def create_model(self, params: Dict[str, Any]):
        """使用工廠函數創建模型"""
        return self.model_factory(params)
    
    def evaluate_params(self, params: Dict[str, Any], X_train, y_train, 
                        cv: int = 5) -> float:
        """評估參數組合"""
        model = self.create_model(params)
        
        # 這裡需要根據具體模型類型實現
        # 優化器不依賴具體模型，只依賴 model_factory
        raise NotImplementedError("Subclasses must implement evaluate_params")
    
    def save_results(self, output_path: Path):
        """保存優化結果"""
        import json
        
        results = {
            'study_name': self.study_name,
            'best_params': self.best_params,
            'best_score': float(self.best_score) if self.best_score else None,
            'n_trials': len(self.history),
            'history': [
                {
                    'trial': i,
                    'params': trial['params'],
                    'score': float(trial['score'])
                }
                for i, trial in enumerate(self.history)
            ]
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)


class ModelOptimizerDecorator:
    """
    模型優化裝飾器 - Decorator Pattern
    為現有模型添加優化功能，不修改原模型
    """
    
    def __init__(self, model_instance, optimizer: BaseOptimizer):
        """
        初始化裝飾器
        
        Args:
            model_instance: 現有模型實例（如 RandomForestModel）
            optimizer: 優化器實例
        """
        self.model = model_instance
        self.optimizer = optimizer
        self.is_optimized = False
        self.optimization_history = []
    
    def optimize(self, X_train: np.ndarray, y_train: np.ndarray,
                 X_test: np.ndarray, y_test: np.ndarray,
                 **kwargs):
        """
        執行超參數優化
        
        不修改原模型，只返回最佳參數
        """
        print(f"\n{'='*60}")
        print(f"開始超參數優化：{self.optimizer.study_name}")
        print(f"模型類型：{self.model.name}")
        print('='*60)
        
        # 執行優化
        result = self.optimizer.optimize(X_train, y_train, X_test, y_test, **kwargs)
        
        self.best_params = result['best_params']
        self.best_score = result['best_score']
        self.is_optimized = True
        self.optimization_history = result.get('history', [])
        
        print(f"\n✓ 優化完成")
        print(f"  最佳分數：{self.best_score:.4f}")
        print(f"  最佳參數：{self.best_params}")
        
        return result
    
    def train_with_best_params(self, X_train: np.ndarray, y_train: np.ndarray):
        """使用最佳參數訓練模型"""
        if not self.is_optimized:
            raise RuntimeError("尚未執行優化，請先呼叫 optimize()")
        
        # 創建新模型實例（不修改原模型）
        optimized_model = self.optimizer.create_model(self.best_params)
        optimized_model.fit(X_train, y_train)
        
        return optimized_model
    
    def get_best_model(self, X_train: np.ndarray, y_train: np.ndarray):
        """獲取最佳模型"""
        return self.train_with_best_params(X_train, y_train)
    
    def __getattr__(self, name):
        """代理其他方法到原模型"""
        return getattr(self.model, name)
