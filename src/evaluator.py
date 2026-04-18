import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


class Evaluator:
    def __init__(self, target_names, output_dir='data'):
        self.target_names = target_names
        self.output_dir = output_dir
        self.results = {}
        
        os.makedirs(output_dir, exist_ok=True)

    def evaluate_single_model(self, model_name, model, X_test, y_test):
        y_pred = model.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision_macro': precision_score(y_test, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_test, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y_test, y_pred, average='macro', zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(
                y_test, y_pred, target_names=self.target_names, output_dict=True
            )
        }
        
        self.results[model_name] = metrics
        return metrics

    def evaluate_all_models(self, models, X_test, y_test):
        print("=" * 60)
        print("开始评估所有模型...")
        print("=" * 60)
        
        for model_name, model in models.items():
            print(f"\n评估 {model_name}...")
            metrics = self.evaluate_single_model(model_name, model, X_test, y_test)
            
            print(f"  准确率: {metrics['accuracy']:.4f}")
            print(f"  精确率: {metrics['precision_macro']:.4f}")
            print(f"  召回率: {metrics['recall_macro']:.4f}")
            print(f"  F1分数: {metrics['f1_macro']:.4f}")
        
        print("\n" + "=" * 60)
        print("所有模型评估完成!")
        print("=" * 60)

    def print_comparison_table(self):
        print("\n" + "=" * 80)
        print("模型性能对比表")
        print("=" * 80)
        print(f"{'模型名称':<25} {'准确率':<12} {'精确率':<12} {'召回率':<12} {'F1分数':<12}")
        print("-" * 80)
        
        for model_name, metrics in self.results.items():
            print(f"{model_name:<25} "
                  f"{metrics['accuracy']:<12.4f} "
                  f"{metrics['precision_macro']:<12.4f} "
                  f"{metrics['recall_macro']:<12.4f} "
                  f"{metrics['f1_macro']:<12.4f}")
        
        print("=" * 80)

    def print_classification_report(self, model_name):
        if model_name not in self.results:
            print(f"未找到模型 {model_name} 的评估结果")
            return
        
        print("\n" + "=" * 60)
        print(f"{model_name} - 详细分类报告")
        print("=" * 60)
        report = self.results[model_name]['classification_report']
        
        print(f"{'类别':<15} {'精确率':<10} {'召回率':<10} {'F1分数':<10} {'样本数':<10}")
        print("-" * 60)
        
        for target_name in self.target_names:
            metrics = report[target_name]
            print(f"{target_name:<15} "
                  f"{metrics['precision']:<10.4f} "
                  f"{metrics['recall']:<10.4f} "
                  f"{metrics['f1-score']:<10.4f} "
                  f"{int(metrics['support']):<10}")
        
        print("-" * 60)
        print(f"{'宏平均':<15} "
              f"{report['macro avg']['precision']:<10.4f} "
              f"{report['macro avg']['recall']:<10.4f} "
              f"{report['macro avg']['f1-score']:<10.4f} "
              f"{int(report['macro avg']['support']):<10}")
        print("=" * 60)

    def plot_confusion_matrix(self, model_name, save_fig=True):
        if model_name not in self.results:
            print(f"未找到模型 {model_name} 的评估结果")
            return
        
        cm = self.results[model_name]['confusion_matrix']
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.target_names,
                    yticklabels=self.target_names)
        plt.title(f'{model_name} - Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save_fig:
            fig_path = os.path.join(self.output_dir, f'{model_name.lower().replace(" ", "_")}_confusion_matrix.png')
            plt.savefig(fig_path, dpi=300, bbox_inches='tight')
            print(f"混淆矩阵已保存到: {fig_path}")
        
        plt.close()

    def plot_model_comparison(self, save_fig=True):
        metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        x = np.arange(len(self.results))
        width = 0.2
        
        fig, ax = plt.subplots(figsize=(12, 7))
        
        for i, (metric, metric_name) in enumerate(zip(metrics, metric_names)):
            values = [self.results[model][metric] for model in self.results]
            ax.bar(x + i * width, values, width, label=metric_name)
        
        ax.set_xlabel('Model')
        ax.set_ylabel('Score')
        ax.set_title('Model Performance Comparison')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(list(self.results.keys()), rotation=15)
        ax.legend()
        ax.set_ylim([0.8, 1.02])
        
        plt.tight_layout()
        
        if save_fig:
            fig_path = os.path.join(self.output_dir, 'model_comparison.png')
            plt.savefig(fig_path, dpi=300, bbox_inches='tight')
            print(f"模型对比图已保存到: {fig_path}")
        
        plt.close()

    def plot_feature_distributions(self, df, feature_names, save_fig=True):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        for i, feature in enumerate(feature_names):
            sns.boxplot(x='target_names', y=feature, data=df, ax=axes[i], palette='Set2', hue='target_names', legend=False)
            axes[i].set_title(f'{feature} Distribution')
            axes[i].set_xlabel('Class')
            axes[i].set_ylabel(feature)
            axes[i].tick_params(axis='x', rotation=15)
        
        plt.tight_layout()
        
        if save_fig:
            fig_path = os.path.join(self.output_dir, 'feature_distributions.png')
            plt.savefig(fig_path, dpi=300, bbox_inches='tight')
            print(f"特征分布图已保存到: {fig_path}")
        
        plt.close()

    def plot_scatter_matrix(self, df, feature_names, save_fig=True):
        sns.set(style="ticks")
        g = sns.pairplot(df, vars=feature_names, hue='target_names', 
                        palette='Set2', diag_kind='kde')
        g.fig.suptitle('Feature Scatter Matrix', y=1.02)
        
        if save_fig:
            fig_path = os.path.join(self.output_dir, 'scatter_matrix.png')
            plt.savefig(fig_path, dpi=300, bbox_inches='tight')
            print(f"散点图矩阵已保存到: {fig_path}")
        
        plt.close()

    def generate_visualizations(self, df, feature_names):
        print("\n" + "=" * 50)
        print("生成可视化图表...")
        print("=" * 50)
        
        for model_name in self.results:
            self.plot_confusion_matrix(model_name)
        
        self.plot_model_comparison()
        self.plot_feature_distributions(df, feature_names)
        self.plot_scatter_matrix(df, feature_names)
        
        print("=" * 50)
        print("可视化图表生成完成!")
        print("=" * 50)

    def evaluation_pipeline(self, models, X_test, y_test, df=None, feature_names=None):
        self.evaluate_all_models(models, X_test, y_test)
        self.print_comparison_table()
        
        for model_name in self.results:
            self.print_classification_report(model_name)
        
        if df is not None and feature_names is not None:
            self.generate_visualizations(df, feature_names)
        
        return self.results
