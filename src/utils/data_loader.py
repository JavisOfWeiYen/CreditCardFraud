"""
數據加載與預處理
Data Loading and Preprocessing
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ..config import DATA_FILE, TEST_SIZE, RANDOM_STATE


class DataLoader:
    """數據加載器 - 負責數據讀取和預處理"""
    
    def __init__(self, data_path: Path = None):
        """初始化數據加載器"""
        self.data_path = data_path or DATA_FILE
        self.df = None
        self.scaler = StandardScaler()
        
    def load(self) -> pd.DataFrame:
        """載入數據集"""
        if not self.data_path.exists():
            raise FileNotFoundError(f"數據文件不存在：{self.data_path}")
        
        self.df = pd.read_csv(self.data_path)
        return self.df
    
    def get_basic_info(self) -> dict:
        """獲取基本資訊"""
        if self.df is None:
            raise ValueError("數據尚未載入，請先呼叫 load()")
        
        return {
            'shape': self.df.shape,
            'columns': list(self.df.columns),
            'dtypes': self.df.dtypes.to_dict(),
            'missing_values': self.df.isnull().sum().to_dict(),
            'class_distribution': self.df['Class'].value_counts().to_dict()
        }
    
    def prepare_features(self):
        """準備特徵和標籤"""
        if self.df is None:
            raise ValueError("數據尚未載入，請先呼叫 load()")
        
        # 排除 Time 特徵（避免時間洩漏）
        X = self.df.drop(['Class', 'Time'], axis=1)
        y = self.df['Class']
        return X.values, y.values
    
    def split_data(self, X: np.ndarray, y: np.ndarray, 
                   stratify: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """分割訓練集和測試集"""
        if stratify:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, 
                test_size=TEST_SIZE, 
                random_state=RANDOM_STATE, 
                stratify=y
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, 
                test_size=TEST_SIZE, 
                random_state=RANDOM_STATE
            )
        
        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train: np.ndarray, X_test: np.ndarray,
                      fit: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """標準化特徵"""
        if fit:
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
        else:
            X_train_scaled = self.scaler.transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled
    
    def get_class_info(self) -> dict:
        """獲取類別資訊"""
        if self.df is None:
            raise ValueError("數據尚未載入，請先呼叫 load()")
        
        class_counts = self.df['Class'].value_counts()
        total = len(self.df)
        
        return {
            'total_samples': total,
            'normal_samples': int(class_counts.get(0, 0)),
            'fraud_samples': int(class_counts.get(1, 0)),
            'fraud_ratio': class_counts.get(1, 0) / total,
            'imbalance_ratio': class_counts.get(0, 0) / max(class_counts.get(1, 1), 1)
        }
