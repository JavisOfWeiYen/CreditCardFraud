"""
數據可視化工具
Visualization Utilities
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional
from matplotlib.figure import Figure

from ..config import FIGURES_DIR, FIGURE_DPI


class Visualizer:
    """可視化工具類"""
    
    def __init__(self, save_dir: Path = None):
        """初始化可視化工具"""
        self.save_dir = save_dir or FIGURES_DIR
        self.save_dir.mkdir(exist_ok=True)
        
        # 設置繪圖風格
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def plot_class_distribution(self, df: pd.DataFrame, title: str = "交易類別分佈") -> Path:
        """繪製類別分佈圖"""
        fig, ax = plt.subplots(figsize=(8, 6))
        class_counts = df['Class'].value_counts()
        
        ax.bar(['正常', '詐欺'], class_counts.values, color=['#2ecc71', '#e74c3c'])
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_ylabel('筆數', fontsize=12)
        
        # 添加數值標籤
        for i, v in enumerate(class_counts.values):
            ax.text(i, v + 1000, f'{v:,}', ha='center', fontsize=11)
        
        plt.tight_layout()
        save_path = self.save_dir / "class_distribution.png"
        fig.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
        plt.close(fig)
        
        return save_path
    
    def plot_amount_distribution(self, df: pd.DataFrame, title: str = "交易金額分佈") -> Path:
        """繪製金額分佈圖"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.hist(df['Amount'], bins=100, edgecolor='black', alpha=0.7, color='#3498db')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('金額 (EUR)', fontsize=12)
        ax.set_ylabel('筆數', fontsize=12)
        
        plt.tight_layout()
        save_path = self.save_dir / "amount_distribution.png"
        fig.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
        plt.close(fig)
        
        return save_path
    
    def plot_hour_distribution(self, df: pd.DataFrame, title: str = "交易時間分佈") -> Path:
        """繪製時間分佈圖"""
        df_copy = df.copy()
        df_copy['Hour'] = (df_copy['Time'] // 3600) % 24
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.hist(df_copy['Hour'], bins=24, edgecolor='black', alpha=0.7, color='#9b59b6')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('小時', fontsize=12)
        ax.set_ylabel('筆數', fontsize=12)
        ax.set_xticks(range(0, 24, 2))
        
        plt.tight_layout()
        save_path = self.save_dir / "hour_distribution.png"
        fig.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
        plt.close(fig)
        
        return save_path
    
    def plot_correlation_heatmap(self, df: pd.DataFrame, 
                                  top_n: int = 15,
                                  title: str = "特徵相關性熱圖") -> Path:
        """繪製相關性熱圖"""
        # 計算與 Class 的相關性
        correlations = df.corr()['Class'].sort_values(ascending=False)
        top_features = correlations.abs().nlargest(top_n).index
        
        fig, ax = plt.subplots(figsize=(12, 10))
        corr_matrix = df[top_features].corr()
        
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                   fmt='.2f', square=True, cbar_kws={'shrink': 0.8}, ax=ax)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        save_path = self.save_dir / "correlation_heatmap.png"
        fig.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
        plt.close(fig)
        
        return save_path
    
    def plot_precision_recall_curve(self, y_true: np.ndarray, 
                                     y_proba: np.ndarray,
                                     model_name: str = "Model",
                                     auprc: float = None) -> Path:
        """繪製 Precision-Recall Curve"""
        from sklearn.metrics import precision_recall_curve, auc
        
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        auprc_score = auc(recall, precision) if auprc is None else auprc
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(recall, precision, label=f'{model_name} (AUPRC={auprc_score:.3f})', linewidth=2)
        ax.plot([0, 1], [0.5, 0.5], 'k--', label='Random')
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
        ax.legend(loc='lower left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = self.save_dir / "precision_recall_curve.png"
        fig.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
        plt.close(fig)
        
        return save_path
    
    def plot_roc_curve(self, y_true: np.ndarray, 
                       y_proba: np.ndarray,
                       model_name: str = "Model",
                       auc_score: float = None) -> Path:
        """繪製 ROC Curve"""
        from sklearn.metrics import roc_curve, auc
        
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc_score_value = auc(fpr, tpr) if auc_score is None else auc_score
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, label=f'{model_name} (AUC={auc_score_value:.3f})', linewidth=2)
        ax.plot([0, 1], [0, 1], 'k--', label='Random')
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curve', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = self.save_dir / "roc_curve.png"
        fig.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
        plt.close(fig)
        
        return save_path
    
    def plot_confusion_matrix(self, y_true: np.ndarray, 
                               y_pred: np.ndarray,
                               model_name: str = "Model") -> Path:
        """繪製混淆矩陣"""
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['正常', '詐欺'], 
                   yticklabels=['正常', '詐欺'])
        ax.set_title(f'Confusion Matrix\n({model_name})', fontsize=14, fontweight='bold')
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('Actual', fontsize=12)
        
        plt.tight_layout()
        save_path = self.save_dir / "confusion_matrix.png"
        fig.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
        plt.close(fig)
        
        return save_path
    
    def plot_model_comparison(self, results: Dict[str, dict]) -> Path:
        """比較多個模型的評估指標"""
        metrics = ['Precision', 'Recall', 'F1-Score', 'AUPRC']
        x = np.arange(len(metrics))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for i, (name, res) in enumerate(results.items()):
            values = [
                res.get('precision', 0),
                res.get('recall', 0),
                res.get('f1', 0),
                res.get('auprc', 0)
            ]
            ax.bar(x + i * width, values, width, label=name[:20])
        
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Model Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x + width / 2)
        ax.set_xticklabels(metrics, fontsize=11)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        save_path = self.save_dir / "model_comparison.png"
        fig.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
        plt.close(fig)
        
        return save_path
