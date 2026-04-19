"""
模型评估模块
提供完整的模型评估功能，包括多种评估指标和可视化
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)


class Evaluator:
    """
    模型评估器

    功能：
    - 计算准确率、精确率、召回率、F1分数
    - 生成混淆矩阵
    - 生成分类报告
    - 多模型性能对比
    """

    def __init__(self, target_names: Optional[List[str]] = None):
        """
        初始化评估器

        Args:
            target_names: 目标类别名称列表
        """
        self.target_names = target_names or ['setosa', 'versicolor', 'virginica']
        self.evaluation_results = {}

    def evaluate(
        self,
        model_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, Any]:
        """
        评估单个模型的性能

        Args:
            model_name: 模型名称
            y_true: 真实标签
            y_pred: 预测标签

        Returns:
            包含评估指标的字典
        """
        # 计算各项指标
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted')
        recall = recall_score(y_true, y_pred, average='weighted')
        f1 = f1_score(y_true, y_pred, average='weighted')

        # 计算每个类别的指标
        precision_per_class = precision_score(y_true, y_pred, average=None)
        recall_per_class = recall_score(y_true, y_pred, average=None)
        f1_per_class = f1_score(y_true, y_pred, average=None)

        # 混淆矩阵
        cm = confusion_matrix(y_true, y_pred)

        results = {
            'model_name': model_name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'precision_per_class': precision_per_class,
            'recall_per_class': recall_per_class,
            'f1_per_class': f1_per_class,
            'confusion_matrix': cm
        }

        self.evaluation_results[model_name] = results

        return results

    def evaluate_model(
        self,
        model,
        model_name: str,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, Any]:
        """
        评估模型并返回详细结果

        Args:
            model: 训练好的模型
            model_name: 模型名称
            X_test: 测试特征
            y_test: 测试标签

        Returns:
            包含评估指标的字典
        """
        y_pred = model.predict(X_test)
        return self.evaluate(model_name, y_test, y_pred)

    def get_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        output_dict: bool = False
    ) -> str:
        """
        获取分类报告

        Args:
            y_true: 真实标签
            y_pred: 预测标签
            output_dict: 是否以字典格式返回

        Returns:
            分类报告字符串或字典
        """
        return classification_report(
            y_true, y_pred,
            target_names=self.target_names,
            output_dict=output_dict
        )

    def get_confusion_matrix_string(self, cm: Optional[np.ndarray] = None) -> str:
        """
        获取格式化的混淆矩阵字符串

        Args:
            cm: 混淆矩阵，如果为None则使用最后一次评估的结果

        Returns:
            格式化的混淆矩阵字符串
        """
        if cm is None:
            if not self.evaluation_results:
                return "暂无混淆矩阵数据"
            cm = list(self.evaluation_results.values())[-1]['confusion_matrix']

        lines = []
        lines.append("\n混淆矩阵:")
        lines.append("-" * 50)

        # 表头
        header = "                " + "  ".join([f"{name:<10}" for name in self.target_names])
        lines.append(header)

        # 矩阵内容
        for i, name in enumerate(self.target_names):
            row = cm[i]
            row_str = f"{name:<15} " + "  ".join([f"{val:<10}" for val in row])
            lines.append(row_str)

        lines.append("-" * 50)

        return "\n".join(lines)

    def get_evaluation_summary(self, model_name: Optional[str] = None) -> str:
        """
        获取评估摘要（格式化字符串）

        Args:
            model_name: 模型名称，如果为None则显示所有模型的摘要

        Returns:
            格式化的评估摘要字符串
        """
        if not self.evaluation_results:
            return "暂无评估数据"

        lines = []

        if model_name is not None:
            # 显示单个模型的详细评估
            if model_name not in self.evaluation_results:
                return f"未找到模型 {model_name} 的评估数据"

            results = self.evaluation_results[model_name]
            lines.append("\n" + "=" * 60)
            lines.append(f"模型评估报告: {model_name}")
            lines.append("=" * 60)

            # 总体指标
            lines.append("\n【总体指标】")
            lines.append(f"  准确率 (Accuracy):    {results['accuracy']:.4f}")
            lines.append(f"  精确率 (Precision):   {results['precision']:.4f}")
            lines.append(f"  召回率 (Recall):      {results['recall']:.4f}")
            lines.append(f"  F1 分数:              {results['f1_score']:.4f}")

            # 各类别指标
            lines.append("\n【各类别指标】")
            lines.append(f"{'类别':<15} {'精确率':<12} {'召回率':<12} {'F1分数':<12}")
            lines.append("-" * 55)

            for i, name in enumerate(self.target_names):
                p = results['precision_per_class'][i]
                r = results['recall_per_class'][i]
                f = results['f1_per_class'][i]
                lines.append(f"{name:<15} {p:<12.4f} {r:<12.4f} {f:<12.4f}")

            # 混淆矩阵
            lines.append(self.get_confusion_matrix_string(results['confusion_matrix']))

            lines.append("=" * 60)

        else:
            # 显示所有模型的对比
            lines.append(self.get_comparison_table())

        return "\n".join(lines)

    def get_comparison_table(self) -> str:
        """
        获取多模型性能对比表格

        Returns:
            格式化的对比表格字符串
        """
        if not self.evaluation_results:
            return "暂无评估数据"

        lines = []
        lines.append("\n" + "=" * 70)
        lines.append("多模型性能对比（测试集）")
        lines.append("=" * 70)
        lines.append(f"{'模型名称':<20} {'准确率':<12} {'精确率':<12} {'召回率':<12} {'F1分数':<12}")
        lines.append("-" * 70)

        # 按准确率排序
        sorted_results = sorted(
            self.evaluation_results.items(),
            key=lambda x: x[1]['accuracy'],
            reverse=True
        )

        for model_name, results in sorted_results:
            acc = results['accuracy']
            pre = results['precision']
            rec = results['recall']
            f1 = results['f1_score']

            lines.append(
                f"{model_name:<20} {acc:<12.4f} {pre:<12.4f} {rec:<12.4f} {f1:<12.4f}"
            )

        lines.append("=" * 70)

        return "\n".join(lines)

    def get_results_dataframe(self) -> pd.DataFrame:
        """
        将评估结果转换为DataFrame

        Returns:
            包含评估结果的DataFrame
        """
        if not self.evaluation_results:
            return pd.DataFrame()

        data = []
        for model_name, results in self.evaluation_results.items():
            data.append({
                '模型名称': model_name,
                '准确率': results['accuracy'],
                '精确率': results['precision'],
                '召回率': results['recall'],
                'F1分数': results['f1_score']
            })

        return pd.DataFrame(data)

    def evaluate_all_models(
        self,
        models: Dict[str, Any],
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, Dict[str, Any]]:
        """
        评估所有模型

        Args:
            models: 模型字典 {模型名: 模型对象}
            X_test: 测试特征
            y_test: 测试标签

        Returns:
            所有模型的评估结果
        """
        print("\n开始评估所有模型...")
        print("-" * 50)

        for model_name, model in models.items():
            print(f"评估: {model_name}")
            self.evaluate_model(model, model_name, X_test, y_test)

        return self.evaluation_results


if __name__ == "__main__":
    # 测试评估器
    from data_processor import DataProcessor
    from model_trainer import ModelTrainer

    # 准备数据
    processor = DataProcessor()
    X_train_scaled, X_test_scaled, y_train, y_test = processor.process()

    # 训练模型
    trainer = ModelTrainer()
    trainer.train_all_models(X_train_scaled, y_train)

    # 评估模型
    evaluator = Evaluator(target_names=processor.target_names)
    evaluator.evaluate_all_models(trainer.models, X_test_scaled, y_test)

    # 显示评估结果
    print(evaluator.get_evaluation_summary())

    # 显示单个模型的详细报告
    print(evaluator.get_evaluation_summary(trainer.best_model_name))
