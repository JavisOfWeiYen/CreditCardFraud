"""
Optuna 超參數優化器
Optuna Hyperparameter Optimizer
"""
from typing import Dict, Any, Optional, Callable
import numpy as np
from pathlib import Path

from .base_optimizer import BaseOptimizer


class OptunaOptimizer(BaseOptimizer):
    """Optuna 優化器 - 使用 Adapter Pattern 適配任何模型"""
    
    def __init__(self, model_factory: Callable, n_trials: int = 50,
                 timeout: Optional[int] = None, study_name: str = None,
                 model_type: str = 'xgboost'):
        """
        初始化 Optuna 優化器
        
        Args:
            model_factory: 模型工廠函數，接收參數字典回傳模型實例
            n_trials: 優化試驗次數
            timeout: 超時時間（秒）
            study_name: 研究名稱
            model_type: 模型類型 (xgboost, lightgbm, random_forest, gradient_boosting)
        """
        super().__init__(model_factory, n_trials, timeout, study_name)
        self.model_type = model_type
        self.study = None
        self.param_spaces = self._create_param_spaces()
    
    def _create_param_spaces(self) -> Dict[str, Dict[str, Any]]:
        """定義各模型的參數搜索空間"""
        return {
            'xgboost': {
                'n_estimators': (100, 1000),
                'max_depth': (3, 15),
                'learning_rate': (0.01, 0.3),
                'subsample': (0.6, 1.0),
                'colsample_bytree': (0.6, 1.0),
                'gamma': (0, 10),
                'reg_alpha': (1e-8, 10.0),
                'reg_lambda': (1e-8, 10.0),
                'scale_pos_weight': (100, 1000)
            },
            'lightgbm': {
                'n_estimators': (100, 1000),
                'max_depth': (3, 20),
                'learning_rate': (0.01, 0.3),
                'num_leaves': (20, 200),
                'subsample': (0.6, 1.0),
                'colsample_bytree': (0.6, 1.0),
                'min_child_samples': (5, 100)
            },
            'random_forest': {
                'n_estimators': (100, 500),
                'max_depth': (5, 50),
                'min_samples_split': (2, 20),
                'min_samples_leaf': (1, 10),
                'max_features': ['sqrt', 'log2', 0.5, 0.7, 1.0]
            },
            'gradient_boosting': {
                'n_estimators': (100, 500),
                'max_depth': (3, 15),
                'learning_rate': (0.01, 0.3),
                'subsample': (0.6, 1.0),
                'min_samples_split': (2, 20),
                'min_samples_leaf': (1, 10)
            }
        }
    
    def get_param_space(self) -> Dict[str, Any]:
        """獲取當前模型的參數搜索空間"""
        return self.param_spaces.get(self.model_type, {})
    
    def _suggest_params(self, trial):
        """根據參數類型建議參數值"""
        space = self.get_param_space()
        params = {}
        
        for param_name, param_range in space.items():
            if isinstance(param_range, tuple):
                if len(param_range) == 2:
                    # 連續參數
                    if param_name in ['learning_rate', 'subsample', 'colsample_bytree']:
                        params[param_name] = trial.suggest_loguniform(param_name, *param_range)
                    elif param_name in ['gamma', 'reg_alpha', 'reg_lambda', 'scale_pos_weight']:
                        if param_name in ['reg_alpha', 'reg_lambda']:
                            params[param_name] = trial.suggest_loguniform(param_name, *param_range)
                        else:
                            params[param_name] = trial.suggest_uniform(param_name, *param_range)
                    else:
                        params[param_name] = trial.suggest_int(param_name, *param_range)
            elif isinstance(param_range, list):
                # 分類參數
                params[param_name] = trial.suggest_categorical(param_name, param_range)
        
        return params
    
    def optimize(self, X_train: np.ndarray, y_train: np.ndarray,
                 X_test: np.ndarray, y_test: np.ndarray,
                 cv: int = 5) -> Dict[str, Any]:
        """執行 Optuna 優化"""
        import optuna
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        import warnings
        warnings.filterwarnings('ignore')
        
        # 建立研究
        self.study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=10),
            study_name=self.study_name,
            load_if_exists=True
        )
        
        # 定義目標函數
        def objective(trial):
            # 建議參數
            params = self._suggest_params(trial)
            
            # 創建模型
            model = self.create_model(params)
            
            # 交叉驗證
            try:
                cv_scores = cross_val_score(
                    model, X_train, y_train,
                    cv=cv,
                    scoring='average_precision',
                    n_jobs=-1,
                    error_score='raise'
                )
                score = np.mean(cv_scores)
                
                # 記錄歷史
                self.history.append({
                    'trial': trial.number,
                    'params': params.copy(),
                    'score': score,
                    'std': np.std(cv_scores)
                })
                
                return score
                
            except Exception as e:
                # 失敗的試驗
                self.history.append({
                    'trial': trial.number,
                    'params': params.copy(),
                    'score': 0,
                    'error': str(e)
                })
                return 0
        
        # 執行優化
        self.study.optimize(
            objective,
            n_trials=self.n_trials,
            timeout=self.timeout,
            show_progress_bar=True
        )
        
        # 保存結果
        self.best_params = self.study.best_params
        self.best_score = self.study.best_value
        
        return {
            'best_params': self.best_params,
            'best_score': self.best_score,
            'study': self.study,
            'history': self.history,
            'n_trials': len(self.history)
        }
    
    def visualize_results(self, save_dir: Path):
        """可視化優化結果"""
        try:
            import optuna.visualization as vis
            
            save_dir = Path(save_dir)
            save_dir.mkdir(exist_ok=True)
            
            # 參數重要性
            fig = vis.plot_param_importances(self.study)
            fig.write_html(save_dir / "param_importance.html")
            
            # 優化歷史
            fig = vis.plot_optimization_history(self.study)
            fig.write_html(save_dir / "optimization_history.html")
            
            # 參數關係
            fig = vis.plot_slice(self.study)
            fig.write_html(save_dir / "param_relationships.html")
            
            # 康托爾圖
            fig = vis.plot_contour(self.study)
            fig.write_html(save_dir / "contour.html")
            
            print(f"\n✓ 可視化結果已保存至：{save_dir}")
            
        except Exception as e:
            print(f"⚠ 可視化失敗：{e}")


class XGBoostOptunaOptimizer(OptunaOptimizer):
    """XGBoost 專用 Optuna 優化器"""
    
    def __init__(self, n_trials: int = 50, timeout: Optional[int] = None):
        from xgboost import XGBClassifier
        
        def factory(params):
            return XGBClassifier(
                **params,
                random_state=42,
                use_label_encoder=False,
                eval_metric='aucpr'
            )
        
        super().__init__(
            model_factory=factory,
            n_trials=n_trials,
            timeout=timeout,
            study_name='XGBoost_Optuna_Optimization',
            model_type='xgboost'
        )


class LightGBMOptunaOptimizer(OptunaOptimizer):
    """LightGBM 專用 Optuna 優化器"""
    
    def __init__(self, n_trials: int = 50, timeout: Optional[int] = None):
        from lightgbm import LGBMClassifier
        
        def factory(params):
            return LGBMClassifier(
                **params,
                random_state=42,
                verbose=-1,
                metric='aucpr'
            )
        
        super().__init__(
            model_factory=factory,
            n_trials=n_trials,
            timeout=timeout,
            study_name='LightGBM_Optuna_Optimization',
            model_type='lightgbm'
        )


class RandomForestOptunaOptimizer(OptunaOptimizer):
    """Random Forest 專用 Optuna 優化器"""
    
    def __init__(self, n_trials: int = 50, timeout: Optional[int] = None):
        from sklearn.ensemble import RandomForestClassifier
        
        def factory(params):
            return RandomForestClassifier(
                **params,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            )
        
        super().__init__(
            model_factory=factory,
            n_trials=n_trials,
            timeout=timeout,
            study_name='RandomForest_Optuna_Optimization',
            model_type='random_forest'
        )
