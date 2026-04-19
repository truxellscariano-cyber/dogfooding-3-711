"""
可视化分析模块
提供特征分布可视化、模型性能对比和混淆矩阵热力图
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Optional, Tuple
from sklearn.datasets import load_iris
from sklearn.metrics import confusion_matrix


class Visualizer:
    """
    鸢尾花数据可视化器

    功能：
    - 特征分布可视化（散点图、箱线图）
    - 模型性能对比柱状图
    - 混淆矩阵热力图
    - 保存图表到文件
    """

    def __init__(self, output_dir: str = "data"):
        """
        初始化可视化器

        Args:
            output_dir: 图表输出目录
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # 设置中文字体支持
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        # 设置样式
        sns.set_style("whitegrid")
        plt.style.use('seaborn-v0_8-darkgrid')

    def plot_feature_distribution(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str],
        target_names: List[str],
        save_path: Optional[str] = None
    ) -> str:
        """
        绘制特征分布散点图矩阵

        Args:
            X: 特征数据
            y: 目标标签
            feature_names: 特征名称列表
            target_names: 目标类别名称列表
            save_path: 保存路径，如果为None则自动命名

        Returns:
            保存的文件路径
        """
        # 创建DataFrame
        df = pd.DataFrame(X, columns=feature_names)
        df['species'] = [target_names[i] for i in y]

        # 创建散点图矩阵
        fig = plt.figure(figsize=(16, 12))

        # 使用pairplot风格的子图
        from pandas.plotting import scatter_matrix
        colors = {'setosa': '#FF6B6B', 'versicolor': '#4ECDC4', 'virginica': '#45B7D1'}

        # 创建颜色映射
        color_list = [colors[target_names[i]] for i in y]

        # 绘制散点图矩阵
        ax = scatter_matrix(
            df[feature_names],
            c=color_list,
            figsize=(16, 12),
            diagonal='hist',
            alpha=0.7,
            s=50,
            marker='o'
        )

        # 添加标题
        fig.suptitle('鸢尾花特征分布散点图矩阵', fontsize=16, fontweight='bold', y=0.995)

        # 添加图例
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor=colors[name], label=name) for name in target_names]
        fig.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(0.98, 0.98))

        plt.tight_layout()

        # 保存图表
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'feature_distribution.png')

        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"特征分布图已保存: {save_path}")

        plt.close()
        return save_path

    def plot_feature_boxplots(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str],
        target_names: List[str],
        save_path: Optional[str] = None
    ) -> str:
        """
        绘制特征箱线图

        Args:
            X: 特征数据
            y: 目标标签
            feature_names: 特征名称列表
            target_names: 目标类别名称列表
            save_path: 保存路径

        Returns:
            保存的文件路径
        """
        # 创建DataFrame
        df = pd.DataFrame(X, columns=feature_names)
        df['species'] = [target_names[i] for i in y]

        # 创建子图
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.ravel()

        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']

        for idx, feature in enumerate(feature_names):
            ax = axes[idx]

            # 为每个类别绘制箱线图
            data_to_plot = [df[df['species'] == name][feature].values for name in target_names]

            bp = ax.boxplot(
                data_to_plot,
                labels=target_names,
                patch_artist=True,
                notch=True
            )

            # 设置颜色
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

            ax.set_title(f'{feature}', fontsize=12, fontweight='bold')
            ax.set_ylabel('数值 (cm)', fontsize=10)
            ax.grid(True, alpha=0.3)

        plt.suptitle('鸢尾花特征箱线图', fontsize=16, fontweight='bold')
        plt.tight_layout()

        # 保存图表
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'feature_boxplots.png')

        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"特征箱线图已保存: {save_path}")

        plt.close()
        return save_path

    def plot_model_comparison(
        self,
        results: Dict[str, Dict[str, float]],
        metrics: List[str] = ['accuracy', 'precision', 'recall', 'f1_score'],
        save_path: Optional[str] = None
    ) -> str:
        """
        绘制模型性能对比柱状图

        Args:
            results: 模型评估结果字典
            metrics: 要对比的指标列表
            save_path: 保存路径

        Returns:
            保存的文件路径
        """
        if not results:
            print("没有模型评估数据可供可视化")
            return ""

        # 准备数据
        model_names = list(results.keys())
        metric_labels = {
            'accuracy': '准确率',
            'precision': '精确率',
            'recall': '召回率',
            'f1_score': 'F1分数'
        }

        # 创建子图
        fig, ax = plt.subplots(figsize=(12, 6))

        x = np.arange(len(model_names))
        width = 0.2
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']

        for idx, metric in enumerate(metrics):
            if metric in results[model_names[0]]:
                values = [results[model][metric] for model in model_names]
                offset = width * (idx - len(metrics) / 2 + 0.5)
                bars = ax.bar(x + offset, values, width, label=metric_labels.get(metric, metric),
                             color=colors[idx % len(colors)], alpha=0.8)

                # 添加数值标签
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.3f}',
                           ha='center', va='bottom', fontsize=8)

        ax.set_xlabel('模型', fontsize=12)
        ax.set_ylabel('分数', fontsize=12)
        ax.set_title('模型性能对比', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=15, ha='right')
        ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()

        # 保存图表
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'model_comparison.png')

        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"模型对比图已保存: {save_path}")

        plt.close()
        return save_path

    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        target_names: List[str],
        model_name: str = "Model",
        save_path: Optional[str] = None
    ) -> str:
        """
        绘制混淆矩阵热力图

        Args:
            y_true: 真实标签
            y_pred: 预测标签
            target_names: 目标类别名称列表
            model_name: 模型名称（用于标题）
            save_path: 保存路径

        Returns:
            保存的文件路径
        """
        # 计算混淆矩阵
        cm = confusion_matrix(y_true, y_pred)

        # 创建热力图
        fig, ax = plt.subplots(figsize=(8, 6))

        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=target_names,
            yticklabels=target_names,
            ax=ax,
            cbar_kws={'label': '样本数量'}
        )

        ax.set_xlabel('预测标签', fontsize=12)
        ax.set_ylabel('真实标签', fontsize=12)
        ax.set_title(f'{model_name} - 混淆矩阵', fontsize=14, fontweight='bold')

        plt.tight_layout()

        # 保存图表
        if save_path is None:
            save_path = os.path.join(self.output_dir, f'confusion_matrix_{model_name.lower()}.png')

        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"混淆矩阵图已保存: {save_path}")

        plt.close()
        return save_path

    def plot_all_confusion_matrices(
        self,
        models: Dict[str, Any],
        X_test: np.ndarray,
        y_test: np.ndarray,
        target_names: List[str],
        save_path: Optional[str] = None
    ) -> List[str]:
        """
        绘制所有模型的混淆矩阵

        Args:
            models: 模型字典
            X_test: 测试特征
            y_test: 测试标签
            target_names: 目标类别名称列表
            save_path: 保存路径前缀

        Returns:
            保存的文件路径列表
        """
        saved_paths = []

        for model_name, model in models.items():
            y_pred = model.predict(X_test)

            if save_path is None:
                path = None
            else:
                path = f"{save_path}_{model_name.lower()}.png"

            saved_path = self.plot_confusion_matrix(
                y_test, y_pred, target_names, model_name, path
            )
            saved_paths.append(saved_path)

        return saved_paths

    def create_full_report(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str],
        target_names: List[str],
        models: Optional[Dict[str, Any]] = None,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
        evaluation_results: Optional[Dict[str, Dict[str, float]]] = None
    ) -> List[str]:
        """
        创建完整的可视化报告

        Args:
            X: 特征数据
            y: 目标标签
            feature_names: 特征名称列表
            target_names: 目标类别名称列表
            models: 模型字典
            X_test: 测试特征
            y_test: 测试标签
            evaluation_results: 评估结果字典

        Returns:
            所有保存的文件路径列表
        """
        print("\n生成可视化报告...")
        print("=" * 50)

        saved_paths = []

        # 1. 特征分布散点图
        print("\n1. 生成特征分布散点图...")
        path = self.plot_feature_distribution(X, y, feature_names, target_names)
        saved_paths.append(path)

        # 2. 特征箱线图
        print("\n2. 生成特征箱线图...")
        path = self.plot_feature_boxplots(X, y, feature_names, target_names)
        saved_paths.append(path)

        # 3. 模型性能对比图
        if evaluation_results:
            print("\n3. 生成模型性能对比图...")
            path = self.plot_model_comparison(evaluation_results)
            saved_paths.append(path)

        # 4. 混淆矩阵
        if models and X_test is not None and y_test is not None:
            print("\n4. 生成混淆矩阵图...")
            paths = self.plot_all_confusion_matrices(
                models, X_test, y_test, target_names
            )
            saved_paths.extend(paths)

        print("\n" + "=" * 50)
        print(f"可视化报告生成完成！共生成 {len(saved_paths)} 张图表")
        print("=" * 50)

        return saved_paths


if __name__ == "__main__":
    # 测试可视化器
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier

    # 加载数据
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = list(iris.feature_names)
    target_names = list(iris.target_names)

    # 划分数据
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 训练模型
    models = {
        'LogisticRegression': LogisticRegression(max_iter=200),
        'SVM': SVC(),
        'RandomForest': RandomForestClassifier(n_estimators=100)
    }

    for name, model in models.items():
        model.fit(X_train, y_train)

    # 评估模型
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    evaluation_results = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        evaluation_results[name] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1_score': f1_score(y_test, y_pred, average='weighted')
        }

    # 创建可视化报告
    visualizer = Visualizer(output_dir="data")
    visualizer.create_full_report(
        X, y, feature_names, target_names,
        models, X_test, y_test, evaluation_results
    )
