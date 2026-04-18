"""
可视化模块 - 提供特征分布、模型性能对比等可视化功能
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris


class Visualizer:
    """数据可视化器"""
    
    def __init__(self, output_dir='output'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.iris = load_iris()
        self.feature_names = self.iris.feature_names
        self.target_names = self.iris.target_names
        
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
    
    def plot_feature_distribution(self, save_path=None, figsize=(15, 10)):
        """绘制特征分布图"""
        df = pd.DataFrame(
            self.iris.data,
            columns=self.feature_names
        )
        df['species'] = [self.target_names[i] for i in self.iris.target]
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        axes = axes.ravel()
        
        for idx, feature in enumerate(self.feature_names):
            for species in self.target_names:
                subset = df[df['species'] == species]
                axes[idx].hist(
                    subset[feature],
                    alpha=0.6,
                    label=species,
                    bins=15
                )
            
            axes[idx].set_xlabel(feature, fontsize=11)
            axes[idx].set_ylabel('Frequency', fontsize=11)
            axes[idx].set_title(f'Distribution of {feature}', fontsize=13, fontweight='bold')
            axes[idx].legend()
            axes[idx].grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'feature_distribution.png')
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"特征分布图已保存到: {save_path}")
        plt.close()
    
    def plot_feature_boxplot(self, save_path=None, figsize=(15, 10)):
        """绘制特征箱线图"""
        df = pd.DataFrame(
            self.iris.data,
            columns=self.feature_names
        )
        df['species'] = [self.target_names[i] for i in self.iris.target]
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        axes = axes.ravel()
        
        for idx, feature in enumerate(self.feature_names):
            df.boxplot(
                column=feature,
                by='species',
                ax=axes[idx],
                grid=False
            )
            axes[idx].set_xlabel('Species', fontsize=11)
            axes[idx].set_ylabel(feature, fontsize=11)
            axes[idx].set_title(f'{feature} by Species', fontsize=13, fontweight='bold')
        
        plt.suptitle('Feature Distribution by Species (Boxplot)', fontsize=15, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'feature_boxplot.png')
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"特征箱线图已保存到: {save_path}")
        plt.close()
    
    def plot_scatter_matrix(self, save_path=None, figsize=(12, 12)):
        """绘制散点图矩阵"""
        df = pd.DataFrame(
            self.iris.data,
            columns=self.feature_names
        )
        df['species'] = [self.target_names[i] for i in self.iris.target]
        
        g = sns.pairplot(
            df,
            hue='species',
            diag_kind='hist',
            corner=False,
            plot_kws={'alpha': 0.6, 's': 50},
            diag_kws={'alpha': 0.6}
        )
        
        g.fig.suptitle('Scatter Matrix of Iris Features', fontsize=15, fontweight='bold', y=1.02)
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'scatter_matrix.png')
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"散点图矩阵已保存到: {save_path}")
        plt.close()
    
    def plot_correlation_heatmap(self, save_path=None, figsize=(10, 8)):
        """绘制特征相关性热力图"""
        df = pd.DataFrame(
            self.iris.data,
            columns=self.feature_names
        )
        
        correlation_matrix = df.corr()
        
        fig, ax = plt.subplots(figsize=figsize)
        
        sns.heatmap(
            correlation_matrix,
            annot=True,
            fmt='.3f',
            cmap='coolwarm',
            center=0,
            square=True,
            linewidths=2,
            ax=ax
        )
        
        ax.set_title('Feature Correlation Heatmap', fontsize=15, fontweight='bold', pad=20)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'correlation_heatmap.png')
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"相关性热力图已保存到: {save_path}")
        plt.close()
    
    def plot_feature_by_class(self, save_path=None, figsize=(15, 5)):
        """绘制各类别的特征均值对比图"""
        df = pd.DataFrame(
            self.iris.data,
            columns=self.feature_names
        )
        df['species'] = [self.target_names[i] for i in self.iris.target]
        
        mean_by_class = df.groupby('species').mean()
        
        fig, ax = plt.subplots(figsize=figsize)
        
        x = np.arange(len(self.feature_names))
        width = 0.25
        
        for i, species in enumerate(self.target_names):
            ax.bar(
                x + i * width,
                mean_by_class.loc[species],
                width,
                label=species,
                alpha=0.8
            )
        
        ax.set_xlabel('Features', fontsize=12)
        ax.set_ylabel('Mean Value (cm)', fontsize=12)
        ax.set_title('Mean Feature Values by Species', fontsize=15, fontweight='bold')
        ax.set_xticks(x + width)
        ax.set_xticklabels([f.replace(' (cm)', '') for f in self.feature_names], rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'feature_by_class.png')
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"类别特征对比图已保存到: {save_path}")
        plt.close()
    
    def generate_all_plots(self):
        """生成所有可视化图表"""
        print("\n" + "="*60)
        print("生成可视化图表")
        print("="*60)
        
        print("\n1. 绘制特征分布图...")
        self.plot_feature_distribution()
        
        print("\n2. 绘制特征箱线图...")
        self.plot_feature_boxplot()
        
        print("\n3. 绘制散点图矩阵...")
        self.plot_scatter_matrix()
        
        print("\n4. 绘制相关性热力图...")
        self.plot_correlation_heatmap()
        
        print("\n5. 绘制类别特征对比图...")
        self.plot_feature_by_class()
        
        print("\n" + "="*60)
        print(f"所有图表已保存到: {self.output_dir}/")
        print("="*60 + "\n")
