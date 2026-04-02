"""
採樣技術 - 處理類別不平衡
Sampling Techniques for Class Imbalance
"""
import numpy as np
from typing import Tuple
from abc import ABC, abstractmethod

from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek


class BaseSampler(ABC):
    """採樣基礎類別"""
    
    def __init__(self, name: str = None):
        self.name = name or self.__class__.__name__
    
    @abstractmethod
    def sample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        對數據進行採樣
        Args:
            X: 特徵
            y: 標籤
        Returns:
            X_sampled, y_sampled
        """
        pass


class SMOTESampler(BaseSampler):
    """SMOTE 過採樣"""
    
    def __init__(self, random_state: int = 42):
        super().__init__(name="SMOTE")
        self.sampler = SMOTE(random_state=random_state)
    
    def sample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self.sampler.fit_resample(X, y)


class ADASYN_Sampler(BaseSampler):
    """ADASYN 過採樣"""
    
    def __init__(self, random_state: int = 42):
        super().__init__(name="ADASYN")
        self.sampler = ADASYN(random_state=random_state)
    
    def sample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self.sampler.fit_resample(X, y)


class Undersampler(BaseSampler):
    """隨機下採樣"""
    
    def __init__(self, random_state: int = 42):
        super().__init__(name="RandomUnderSampler")
        self.sampler = RandomUnderSampler(random_state=random_state)
    
    def sample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self.sampler.fit_resample(X, y)


class SMOTETomekSampler(BaseSampler):
    """SMOTE + Tomek Links 組合採樣"""
    
    def __init__(self, random_state: int = 42):
        super().__init__(name="SMOTETomek")
        self.sampler = SMOTETomek(random_state=random_state)
    
    def sample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self.sampler.fit_resample(X, y)


class SamplingFactory:
    """採樣工廠 - 根據類型創建採樣器"""
    
    SAMPLERS = {
        'smote': SMOTESampler,
        'adasyn': ADASYN_Sampler,
        'undersample': Undersampler,
        'smotetomek': SMOTETomekSampler,
        'none': lambda: BaseSampler('No Sampling')
    }
    
    @classmethod
    def create(cls, sampler_type: str, **kwargs) -> BaseSampler:
        """創建採樣器"""
        sampler_class = cls.SAMPLERS.get(sampler_type.lower())
        if sampler_class is None:
            raise ValueError(f"不支援的採樣類型：{sampler_type}")
        return sampler_class(**kwargs)
    
    @classmethod
    def list_available(cls) -> list:
        """列出所有可用的採樣方法"""
        return list(cls.SAMPLERS.keys())
