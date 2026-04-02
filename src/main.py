#!/usr/bin/env python3
"""
信用卡詐欺偵測 - 主程式入口
Credit Card Fraud Detection - Main Entry Point

使用設計模式：
- Strategy Pattern: 不同模型可替換
- Template Method: BaseModel 定義訓練流程
- Factory Pattern: 模型工廠
"""
import sys
from pathlib import Path

# 加入父目錄到路徑
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import DATA_FILE, FIGURES_DIR
from src.utils.data_loader import DataLoader
from src.utils.visualizer import Visualizer
from src.utils.metrics import MetricsCalculator
from src.models.logistic_regression import LogisticRegressionModel
from src.models.random_forest import RandomForestModel


def run_eda():
    """執行數據探索分析"""
    print("="*60)
    print("步驟 1: 數據探索分析 (EDA)")
    print("="*60)
    
    # 載入數據
    loader = DataLoader()
    df = loader.load()
    
    # 基本資訊
    info = loader.get_basic_info()
    print(f"\n數據形狀：{info['shape']}")
    print(f"欄位：{info['columns']}")
    
    # 類別資訊
    class_info = loader.get_class_info()
    print(f"\n類別分佈:")
    print(f"  總樣本數：{class_info['total_samples']:,}")
    print(f"  正常交易：{class_info['normal_samples']:,} ({class_info['normal_samples']/class_info['total_samples']*100:.2f}%)")
    print(f"  詐欺交易：{class_info['fraud_samples']:,} ({class_info['fraud_ratio']*100:.2f}%)")
    print(f"  不平衡比例：{class_info['imbalance_ratio']:.0f}:1")
    
    # 可視化
    visualizer = Visualizer()
    print("\n生成可視化圖表...")
    visualizer.plot_class_distribution(df)
    visualizer.plot_amount_distribution(df)
    visualizer.plot_hour_distribution(df)
    visualizer.plot_correlation_heatmap(df)
    
    print("\n✓ EDA 完成")
    return df


def train_and_evaluate_models(df):
    """訓練並評估多個模型"""
    print("\n" + "="*60)
    print("步驟 2: 模型訓練與評估")
    print("="*60)
    
    # 準備數據
    loader = DataLoader()
    X, y = loader.prepare_features(df)
    
    # 分割數據
    X_train, X_test, y_train, y_test = loader.split_data(X, y)
    print(f"\n數據分割:")
    print(f"  訓練集：{X_train.shape[0]:,} 筆")
    print(f"  測試集：{X_test.shape[0]:,} 筆")
    print(f"  測試集詐欺比例：{y_test.mean()*100:.2f}%")
    
    # 標準化
    X_train_scaled, X_test_scaled = loader.scale_features(X_train, X_test)
    
    # 定義模型列表 (Strategy Pattern)
    models = [
        LogisticRegressionModel(),
        RandomForestModel()
    ]
    
    # 訓練和評估
    results = {}
    for model in models:
        # 訓練
        model.train(X_train_scaled, y_train)
        
        # 評估
        metrics = model.evaluate(X_test_scaled, y_test)
        results[model.name] = metrics
    
    # 可視化比較
    visualizer = Visualizer()
    print("\n生成模型比較圖表...")
    visualizer.plot_model_comparison(results)
    
    # 最佳模型
    best_model_name = max(results, key=lambda x: x['auprc'])
    best_result = results[best_model_name]
    
    print("\n" + "="*60)
    print(f"最佳模型：{best_model_name}")
    print(f"AUPRC: {best_result['auprc']:.4f}")
    print("="*60)
    
    return results


def main():
    """主函數"""
    print("\n" + "="*60)
    print("信用卡詐欺偵測系統")
    print("Credit Card Fraud Detection System")
    print("="*60)
    
    try:
        # 步驟 1: 數據探索分析
        df = run_eda()
        
        # 步驟 2: 模型訓練與評估
        results = train_and_evaluate_models(df)
        
        print("\n" + "="*60)
        print("✓ 分析完成！")
        print("="*60)
        
    except FileNotFoundError as e:
        print(f"\n✗ 錯誤：{e}")
        print("請確認數據文件存在")
    except Exception as e:
        print(f"\n✗ 發生錯誤：{e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
