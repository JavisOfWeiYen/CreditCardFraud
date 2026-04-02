#!/usr/bin/env python3
"""
信用卡詐欺偵測 - 數據探索與初步分析
Credit Card Fraud Detection - Exploratory Data Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 設置繪圖風格
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# 數據路徑（相對於 src/ 目錄，向上找 data/）
DATA_FILE = Path(__file__).parent.parent / "data" / "creditcard.csv"


def load_data():
    """載入數據集"""
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"數據文件不存在：{DATA_FILE}")
    
    df = pd.read_csv(DATA_FILE)
    print(f"✓ 數據載入成功")
    print(f"  資料形狀：{df.shape}")
    return df


def basic_info(df):
    """基本資訊"""
    print("\n=== 基本資訊 ===")
    print(f"\n前 5 筆資料:")
    print(df.head())
    
    print(f"\n資料類型:")
    print(df.dtypes)
    
    print(f"\n缺失值統計:")
    print(df.isnull().sum())


def class_distribution(df):
    """類別分佈分析"""
    print("\n=== 詐欺類別分佈 ===")
    
    class_counts = df['Class'].value_counts()
    print(f"\n正常交易 (0): {class_counts[0]:,} 筆 ({class_counts[0]/len(df)*100:.2f}%)")
    print(f"詐欺交易 (1): {class_counts[1]:,} 筆 ({class_counts[1]/len(df)*100:.2f}%)")
    
    # 不平衡比例
    ratio = class_counts[0] / class_counts[1]
    print(f"\n不平衡比例：{ratio:.0f}:1 (正常：詐欺)")


def feature_statistics(df):
    """特徵統計"""
    print("\n=== 特徵統計 ===")
    print("\n數值特徵描述:")
    print(df.describe())


def visualize_distribution(df):
    """可視化分佈"""
    print("\n=== 生成可視化圖表 ===")
    
    save_dir = Path(__file__).parent.parent / "figures"
    save_dir.mkdir(exist_ok=True)
    
    # 1. 類別分佈圖
    plt.figure(figsize=(8, 6))
    class_counts = df['Class'].value_counts()
    plt.bar(['正常', '詐欺'], class_counts.values, color=['green', 'red'])
    plt.title('交易類別分佈')
    plt.ylabel('筆數')
    for i, v in enumerate(class_counts.values):
        plt.text(i, v + 1000, f'{v:,}', ha='center')
    plt.tight_layout()
    plt.savefig(save_dir / "class_distribution.png", dpi=150)
    print(f"✓ 類別分佈圖：{save_dir / 'class_distribution.png'}")
    
    # 2. 交易金額分佈
    plt.figure(figsize=(10, 6))
    plt.hist(df['Amount'], bins=100, edgecolor='black', alpha=0.7)
    plt.title('交易金額分佈')
    plt.xlabel('金額 (EUR)')
    plt.ylabel('筆數')
    plt.tight_layout()
    plt.savefig(save_dir / "amount_distribution.png", dpi=150)
    print(f"✓ 金額分佈圖：{save_dir / 'amount_distribution.png'}")
    
    # 3. 時間分佈（小時）
    df['Hour'] = (df['Time'] // 3600) % 24
    plt.figure(figsize=(12, 6))
    plt.hist(df['Hour'], bins=24, edgecolor='black', alpha=0.7)
    plt.title('交易時間分佈（小時）')
    plt.xlabel('小時')
    plt.ylabel('筆數')
    plt.tight_layout()
    plt.savefig(save_dir / "hour_distribution.png", dpi=150)
    print(f"✓ 時間分佈圖：{save_dir / 'hour_distribution.png'}")


def correlation_analysis(df):
    """相關性分析"""
    print("\n=== 相關性分析 ===")
    
    # 計算與 Class 的相關性
    correlations = df.corr()['Class'].sort_values(ascending=False)
    
    print("\n與詐欺標籤相關性最高的前 10 個特徵:")
    print(correlations.head(10))
    
    print("\n與詐欺標籤相關性最低的前 10 個特徵:")
    print(correlations.tail(10))
    
    # 相關性熱圖（選取部分特徵）
    save_dir = Path(__file__).parent.parent / "figures"
    save_dir.mkdir(exist_ok=True)
    
    plt.figure(figsize=(12, 10))
    # 選取與 Class 相關性最高的幾個特徵
    top_features = correlations.abs().nlargest(15).index
    corr_matrix = df[top_features].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
                fmt='.2f', square=True, cbar_kws={'shrink': 0.8})
    plt.title('特徵相關性熱圖')
    plt.tight_layout()
    
    plt.savefig(save_dir / "correlation_heatmap.png", dpi=150)
    print(f"✓ 相關性熱圖：{save_dir / 'correlation_heatmap.png'}")


def main():
    """主函數"""
    print("=" * 60)
    print("信用卡詐欺偵測 - 數據探索分析")
    print("=" * 60)
    
    try:
        # 載入數據
        df = load_data()
        
        # 基本資訊
        basic_info(df)
        
        # 類別分佈
        class_distribution(df)
        
        # 特徵統計
        feature_statistics(df)
        
        # 可視化
        visualize_distribution(df)
        
        # 相關性分析
        correlation_analysis(df)
        
        print("\n" + "=" * 60)
        print("✓ 數據探索分析完成！")
        print("=" * 60)
        
    except FileNotFoundError as e:
        print(f"\n✗ 錯誤：{e}")
        print("請先下載數據集到本目錄")
    except Exception as e:
        print(f"\n✗ 發生錯誤：{e}")


if __name__ == "__main__":
    main()
