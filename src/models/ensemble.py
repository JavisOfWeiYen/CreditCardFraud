"""
集成學習模型
Ensemble Learning Models - 使用 Composite Pattern
"""
import numpy as np
from typing import List, Dict, Any, Optional, Union
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.base import BaseEstimator, ClassifierMixin

from .base import BaseModel


class EnsembleModel(BaseModel):
    """
    集成模型基礎類別
    使用 Composite Pattern 組合多個模型
    """
    
    def __init__(self, models: List[tuple], voting: str = 'soft', name: str = "Ensemble"):
        """
        初始化集成模型
        
        Args:
            models: 模型列表，格式為 [(name, model), ...]
            voting: 'hard' 或 'soft'
            name: 模型名稱
        """
        super().__init__(name=name)
        self.models = models
        self.voting = voting
        self.voting_classifier = None
        self.is_fitted = False
    
    def build_model(self) -> VotingClassifier:
        """建立集成模型"""
        return VotingClassifier(
            estimators=self.models,
            voting=self.voting,
            n_jobs=-1
        )
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> 'EnsembleModel':
        """訓練集成模型"""
        print(f"\n{'='*60}")
        print(f"訓練集成模型：{self.name}")
        print(f"投票方式：{self.voting}")
        print(f"包含模型：{', '.join([name for name, _ in self.models])}")
        print('='*60)
        
        self.voting_classifier = self.build_model()
        self.voting_classifier.fit(X_train, y_train)
        self.is_fitted = True
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """預測類別"""
        if not self.is_fitted:
            raise RuntimeError("模型尚未訓練，請先呼叫 train()")
        return self.voting_classifier.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """預測機率"""
        if not self.is_fitted:
            raise RuntimeError("模型尚未訓練，請先呼叫 train()")
        return self.voting_classifier.predict_proba(X)
    
    def get_individual_predictions(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """獲取每個模型的預測結果"""
        if not self.is_fitted:
            raise RuntimeError("模型尚未訓練，請先呼叫 train()")
        
        # 使用 VotingClassifier 的 estimators_ 屬性
        predictions = {}
        for i, (name, _) in enumerate(self.models):
            if hasattr(self.voting_classifier, 'estimators_'):
                predictions[name] = self.voting_classifier.estimators_[i].predict(X)
        
        return predictions
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """評估集成模型"""
        from ..utils.metrics import MetricsCalculator
        
        y_pred = self.predict(X_test)
        
        # Hard voting 不支援 predict_proba
        if self.voting == 'soft':
            y_proba = self.predict_proba(X_test)[:, 1]
            metrics = MetricsCalculator.calculate_all_metrics(y_test, y_pred, y_proba)
        else:
            metrics = MetricsCalculator.calculate_basic_metrics(y_test, y_pred)
            metrics['auprc'] = 0  # 無法計算
            metrics['auc_roc'] = 0  # 無法計算
        
        # 打印評估結果
        print(f"\n評估結果:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1']:.4f}")
        if self.voting == 'soft':
            print(f"  AUPRC:     {metrics['auprc']:.4f} ⭐ (主要指標)")
            print(f"  AUC-ROC:   {metrics['auc_roc']:.4f}")
        
        print(f"\n分類報告:")
        print(MetricsCalculator.get_classification_report(y_test, y_pred))
        
        # 分析個別模型貢獻（僅 soft voting）
        if self.voting == 'soft':
            print(f"\n個別模型預測一致性分析:")
            individual_preds = self.get_individual_predictions(X_test)
            
            # 計算模型間一致性
            model_names = list(individual_preds.keys())
            if len(model_names) >= 2:
                agreement = np.mean(individual_preds[model_names[0]] == individual_preds[model_names[1]])
                print(f"  模型間一致性：{agreement*100:.2f}%")
        
        return {
            'model_name': self.name,
            'model': self.voting_classifier,
            'y_pred': y_pred,
            'y_proba': y_proba if self.voting == 'soft' else None,
            **metrics
        }


class StackingEnsembleModel(BaseModel):
    """
    Stacking 集成模型
    使用多層模型堆疊
    """
    
    def __init__(self, base_models: List[tuple], meta_model: BaseEstimator, 
                 cv: int = 5, name: str = "StackingEnsemble"):
        """
        初始化 Stacking 模型
        
        Args:
            base_models: 基礎模型列表
            meta_model: 元模型（最終模型）
            cv: 交叉驗證折數
            name: 模型名稱
        """
        super().__init__(name=name)
        self.base_models = base_models
        self.meta_model = meta_model
        self.cv = cv
        self.stacking_classifier = None
        self.is_fitted = False
    
    def build_model(self) -> StackingClassifier:
        """建立 Stacking 模型"""
        return StackingClassifier(
            estimators=self.base_models,
            final_estimator=self.meta_model,
            cv=self.cv,
            n_jobs=-1,
            passthrough=False
        )
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> 'StackingEnsembleModel':
        """訓練 Stacking 模型"""
        print(f"\n{'='*60}")
        print(f"訓練 Stacking 集成模型：{self.name}")
        print(f"基礎模型：{', '.join([name for name, _ in self.base_models])}")
        print(f"元模型：{self.meta_model.__class__.__name__}")
        print('='*60)
        
        self.stacking_classifier = self.build_model()
        self.stacking_classifier.fit(X_train, y_train)
        self.is_fitted = True
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """預測類別"""
        if not self.is_fitted:
            raise RuntimeError("模型尚未訓練，請先呼叫 train()")
        return self.stacking_classifier.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """預測機率"""
        if not self.is_fitted:
            raise RuntimeError("模型尚未訓練，請先呼叫 train()")
        return self.stacking_classifier.predict_proba(X)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """評估 Stacking 模型"""
        from ..utils.metrics import MetricsCalculator
        
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)[:, 1]
        
        metrics = MetricsCalculator.calculate_all_metrics(y_test, y_pred, y_proba)
        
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
            'model': self.stacking_classifier,
            'y_pred': y_pred,
            'y_proba': y_proba,
            **metrics
        }


class WeightedVotingEnsemble:
    """
    加權投票集成
    根據模型性能分配權重
    """
    
    def __init__(self, models: List[tuple], weights: Optional[List[float]] = None, 
                 name: str = "WeightedVoting"):
        """
        初始化加權投票模型
        
        Args:
            models: 模型列表
            weights: 模型權重（None 則平均分配）
            name: 模型名稱
        """
        self.name = name
        self.models = models
        self.weights = weights
        self.fitted_models = []
        self.is_fitted = False
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> 'WeightedVotingEnsemble':
        """訓練所有模型"""
        print(f"\n{'='*60}")
        print(f"訓練加權投票集成：{self.name}")
        print(f"模型數量：{len(self.models)}")
        if self.weights:
            print(f"權重：{dict(zip([name for name, _ in self.models], self.weights))}")
        print('='*60)
        
        self.fitted_models = []
        for name, model in self.models:
            print(f"  訓練 {name}...")
            model.fit(X_train, y_train)
            self.fitted_models.append((name, model))
        
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """加權投票預測"""
        if not self.is_fitted:
            raise RuntimeError("模型尚未訓練，請先呼叫 train()")
        
        # 獲取所有模型的預測機率
        probas = []
        for name, model in self.fitted_models:
            proba = model.predict_proba(X)[:, 1]
            probas.append(proba)
        
        probas = np.array(probas)
        
        # 加權平均
        if self.weights:
            weights = np.array(self.weights)
            weights = weights / weights.sum()  # 歸一化
        else:
            weights = np.ones(len(self.fitted_models)) / len(self.fitted_models)
        
        weighted_proba = np.average(probas, axis=0, weights=weights)
        
        # 閾值 0.5
        return (weighted_proba >= 0.5).astype(int)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """返回加權機率"""
        if not self.is_fitted:
            raise RuntimeError("模型尚未訓練，請先呼叫 train()")
        
        probas = []
        for name, model in self.fitted_models:
            proba = model.predict_proba(X)[:, 1]
            probas.append(proba)
        
        probas = np.array(probas)
        
        if self.weights:
            weights = np.array(self.weights)
            weights = weights / weights.sum()
        else:
            weights = np.ones(len(self.fitted_models)) / len(self.fitted_models)
        
        weighted_proba = np.average(probas, axis=0, weights=weights)
        
        # 返回二維機率
        return np.column_stack([1 - weighted_proba, weighted_proba])
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """評估加權投票模型"""
        from ..utils.metrics import MetricsCalculator
        
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)[:, 1]
        
        metrics = MetricsCalculator.calculate_all_metrics(y_test, y_pred, y_proba)
        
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
            'model': self.fitted_models,
            'y_pred': y_pred,
            'y_proba': y_proba,
            **metrics
        }
