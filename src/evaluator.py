"""
模型评估模块 - 包含多种评估指标、混淆矩阵和可视化功能
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)


class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, target_names=None):
        self.target_names = target_names
        self.evaluation_results = {}
    
    def evaluate_model(self, model, X_test, y_test, model_name='Model'):
        """评估单个模型"""
        y_pred = model.predict(X_test)
        
        results = {
            'model_name': model_name,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision_macro': precision_score(y_test, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_test, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y_test, y_pred, average='macro', zero_division=0),
            'precision_weighted': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall_weighted': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1_weighted': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(
                y_test, y_pred, target_names=self.target_names, zero_division=0
            ),
            'y_pred': y_pred,
            'y_test': y_test
        }
        
        self.evaluation_results[model_name] = results
        
        return results
    
    def evaluate_multiple_models(self, models_dict, X_test, y_test):
        """评估多个模型"""
        all_results = {}
        
        for model_name, model in models_dict.items():
            print(f"评估 {model_name}...")
            all_results[model_name] = self.evaluate_model(
                model, X_test, y_test, model_name
            )
        
        return all_results
    
    def get_comparison_table(self):
        """获取多模型性能对比表格"""
        if not self.evaluation_results:
            raise ValueError("请先评估模型")
        
        comparison_data = []
        
        for model_name, results in self.evaluation_results.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': results['accuracy'],
                'Precision (Macro)': results['precision_macro'],
                'Recall (Macro)': results['recall_macro'],
                'F1 (Macro)': results['f1_macro'],
                'Precision (Weighted)': results['precision_weighted'],
                'Recall (Weighted)': results['recall_weighted'],
                'F1 (Weighted)': results['f1_weighted']
            })
        
        df = pd.DataFrame(comparison_data)
        df = df.sort_values('Accuracy', ascending=False)
        
        return df
    
    def print_evaluation_report(self, model_name=None):
        """打印评估报告"""
        if not self.evaluation_results:
            print("尚未评估任何模型")
            return
        
        if model_name:
            if model_name not in self.evaluation_results:
                print(f"未找到模型: {model_name}")
                return
            results_to_print = {model_name: self.evaluation_results[model_name]}
        else:
            results_to_print = self.evaluation_results
        
        for name, results in results_to_print.items():
            print("\n" + "="*60)
            print(f"模型评估报告: {name}")
            print("="*60)
            
            print(f"\n准确率: {results['accuracy']:.4f}")
            print(f"精确率 (Macro): {results['precision_macro']:.4f}")
            print(f"召回率 (Macro): {results['recall_macro']:.4f}")
            print(f"F1分数 (Macro): {results['f1_macro']:.4f}")
            
            print("\n" + "-"*60)
            print("分类报告:")
            print("-"*60)
            print(results['classification_report'])
            
            print("\n" + "-"*60)
            print("混淆矩阵:")
            print("-"*60)
            print(results['confusion_matrix'])
            
            print("="*60 + "\n")
    
    def print_comparison_table(self):
        """打印多模型性能对比表格"""
        df = self.get_comparison_table()
        
        print("\n" + "="*80)
        print("多模型性能对比")
        print("="*80)
        print(df.to_string(index=False))
        print("="*80 + "\n")
    
    def plot_confusion_matrix(self, model_name=None, save_path=None, figsize=(8, 6)):
        """绘制混淆矩阵热力图"""
        if not self.evaluation_results:
            raise ValueError("请先评估模型")
        
        if model_name:
            if model_name not in self.evaluation_results:
                raise ValueError(f"未找到模型: {model_name}")
            results_to_plot = {model_name: self.evaluation_results[model_name]}
        else:
            results_to_plot = self.evaluation_results
        
        n_models = len(results_to_plot)
        fig, axes = plt.subplots(1, n_models, figsize=(figsize[0] * n_models, figsize[1]))
        
        if n_models == 1:
            axes = [axes]
        
        for idx, (name, results) in enumerate(results_to_plot.items()):
            cm = results['confusion_matrix']
            
            sns.heatmap(
                cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=self.target_names if self.target_names is not None else range(cm.shape[0]),
                yticklabels=self.target_names if self.target_names is not None else range(cm.shape[0]),
                ax=axes[idx]
            )
            
            axes[idx].set_title(f'Confusion Matrix - {name}', fontsize=14, fontweight='bold')
            axes[idx].set_ylabel('True Label', fontsize=12)
            axes[idx].set_xlabel('Predicted Label', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"混淆矩阵已保存到: {save_path}")
        
        plt.close()
    
    def plot_model_comparison(self, save_path=None, figsize=(12, 6)):
        """绘制多模型性能对比柱状图"""
        df = self.get_comparison_table()
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        metrics_macro = ['Accuracy', 'Precision (Macro)', 'Recall (Macro)', 'F1 (Macro)']
        metrics_weighted = ['Accuracy', 'Precision (Weighted)', 'Recall (Weighted)', 'F1 (Weighted)']
        
        x = np.arange(len(df))
        width = 0.2
        
        for i, metric in enumerate(metrics_macro):
            axes[0].bar(x + i * width, df[metric], width, label=metric)
        
        axes[0].set_xlabel('Model', fontsize=12)
        axes[0].set_ylabel('Score', fontsize=12)
        axes[0].set_title('Model Performance (Macro Average)', fontsize=14, fontweight='bold')
        axes[0].set_xticks(x + width * 1.5)
        axes[0].set_xticklabels(df['Model'], rotation=45, ha='right')
        axes[0].legend(loc='lower right')
        axes[0].set_ylim([0, 1.1])
        axes[0].grid(axis='y', alpha=0.3)
        
        for i, metric in enumerate(metrics_weighted):
            axes[1].bar(x + i * width, df[metric], width, label=metric)
        
        axes[1].set_xlabel('Model', fontsize=12)
        axes[1].set_ylabel('Score', fontsize=12)
        axes[1].set_title('Model Performance (Weighted Average)', fontsize=14, fontweight='bold')
        axes[1].set_xticks(x + width * 1.5)
        axes[1].set_xticklabels(df['Model'], rotation=45, ha='right')
        axes[1].legend(loc='lower right')
        axes[1].set_ylim([0, 1.1])
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"性能对比图已保存到: {save_path}")
        
        plt.close()
    
    def get_best_model(self, metric='accuracy'):
        """获取最佳模型"""
        if not self.evaluation_results:
            raise ValueError("请先评估模型")
        
        best_score = -np.inf
        best_name = None
        
        for model_name, results in self.evaluation_results.items():
            if results[metric] > best_score:
                best_score = results[metric]
                best_name = model_name
        
        return best_name, best_score
