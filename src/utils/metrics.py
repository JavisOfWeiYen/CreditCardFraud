"""
模型評估指標計算器
Metrics Calculator
"""
import numpy as np
from typing import Dict, Tuple
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    precision_recall_curve, roc_curve, auc, classification_report,
    confusion_matrix
)


class MetricsCalculator:
    """模型評估指標計算器"""
    
    @staticmethod
    def calculate_basic_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """計算基本評估指標"""
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0)
        }
    
    @staticmethod
    def calculate_auprc(y_true: np.ndarray, y_proba: np.ndarray) -> float:
        """計算 AUPRC (Area Under Precision-Recall Curve)"""
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        return auc(recall, precision)
    
    @staticmethod
    def calculate_auc_roc(y_true: np.ndarray, y_proba: np.ndarray) -> float:
        """計算 AUC-ROC"""
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        return auc(fpr, tpr)
    
    @staticmethod
    def calculate_all_metrics(y_true: np.ndarray, 
                              y_pred: np.ndarray,
                              y_proba: np.ndarray = None) -> Dict[str, float]:
        """計算所有評估指標"""
        metrics = MetricsCalculator.calculate_basic_metrics(y_true, y_pred)
        
        if y_proba is not None:
            metrics['auprc'] = MetricsCalculator.calculate_auprc(y_true, y_proba)
            metrics['auc_roc'] = MetricsCalculator.calculate_auc_roc(y_true, y_proba)
        
        return metrics
    
    @staticmethod
    def get_classification_report(y_true: np.ndarray, 
                                   y_pred: np.ndarray,
                                   target_names: list = None) -> str:
        """獲取分類報告"""
        if target_names is None:
            target_names = ['正常', '詐欺']
        
        return classification_report(y_true, y_pred, 
                                     target_names=target_names,
                                     zero_division=0)
    
    @staticmethod
    def get_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """獲取混淆矩陣"""
        return confusion_matrix(y_true, y_pred)
    
    @staticmethod
    def print_metrics_summary(metrics: Dict[str, float], 
                              primary_metric: str = 'auprc'):
        """打印評估指標摘要"""
        print("\n" + "="*60)
        print("模型評估結果")
        print("="*60)
        
        for metric, value in metrics.items():
            marker = " ⭐" if metric == primary_metric else ""
            print(f"  {metric.upper():12}: {value:.4f}{marker}")
        
        print("="*60)
