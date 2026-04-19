"""
模型训练模块
支持多种机器学习模型的训练和交叉验证
"""

import os
import pickle
import numpy as np
from typing import Dict, Any, Optional, Tuple
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold


class ModelTrainer:
    """
    多模型训练器

    功能：
    - 支持逻辑回归、SVM、随机森林三种模型
    - 使用交叉验证评估模型性能
    - 自动选择最佳模型
    - 模型持久化保存
    """

    def __init__(self, model_dir: str = "data"):
        """
        初始化模型训练器

        Args:
            model_dir: 模型保存目录，默认"data"
        """
        self.model_dir = model_dir
        self.models = {}
        self.cv_results = {}
        self.best_model = None
        self.best_model_name = None
        self.best_score = 0.0

        # 确保模型目录存在
        os.makedirs(model_dir, exist_ok=True)

        # 初始化模型
        self._init_models()

    def _init_models(self):
        """初始化所有可用的模型"""
        self.models = {
            'LogisticRegression': LogisticRegression(
                max_iter=200,
                random_state=42,
                multi_class='multinomial'
            ),
            'SVM': SVC(
                kernel='rbf',
                probability=True,
                random_state=42
            ),
            'RandomForest': RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )
        }

    def train_single_model(
        self,
        model_name: str,
        X_train: np.ndarray,
        y_train: np.ndarray
    ) -> Any:
        """
        训练单个模型

        Args:
            model_name: 模型名称
            X_train: 训练特征
            y_train: 训练标签

        Returns:
            训练好的模型对象
        """
        if model_name not in self.models:
            raise ValueError(f"未知模型: {model_name}，可用模型: {list(self.models.keys())}")

        model = self.models[model_name]
        model.fit(X_train, y_train)

        return model

    def cross_validate(
        self,
        model_name: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        cv: int = 5
    ) -> Dict[str, Any]:
        """
        对模型进行交叉验证

        Args:
            model_name: 模型名称
            X_train: 训练特征
            y_train: 训练标签
            cv: 交叉验证折数，默认5

        Returns:
            包含交叉验证结果的字典
        """
        if model_name not in self.models:
            raise ValueError(f"未知模型: {model_name}")

        model = self.models[model_name]

        # 使用分层K折交叉验证
        cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

        # 执行交叉验证
        scores = cross_val_score(model, X_train, y_train, cv=cv_strategy, scoring='accuracy')

        results = {
            'model_name': model_name,
            'cv_scores': scores,
            'mean_score': scores.mean(),
            'std_score': scores.std(),
            'min_score': scores.min(),
            'max_score': scores.max()
        }

        self.cv_results[model_name] = results

        return results

    def train_all_models(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        cv: int = 5
    ) -> Dict[str, Any]:
        """
        训练所有模型并进行交叉验证

        Args:
            X_train: 训练特征
            y_train: 训练标签
            cv: 交叉验证折数

        Returns:
            所有模型的交叉验证结果
        """
        print("\n开始训练所有模型...")
        print("-" * 50)

        for model_name in self.models.keys():
            print(f"\n正在训练: {model_name}")

            # 交叉验证
            cv_result = self.cross_validate(model_name, X_train, y_train, cv)

            print(f"  交叉验证准确率: {cv_result['mean_score']:.4f} (+/- {cv_result['std_score']*2:.4f})")
            print(f"  各折得分: {cv_result['cv_scores'].round(4)}")

            # 在全量训练数据上训练最终模型
            trained_model = self.train_single_model(model_name, X_train, y_train)
            self.models[model_name] = trained_model

        # 选择最佳模型
        self._select_best_model()

        return self.cv_results

    def _select_best_model(self):
        """根据交叉验证结果选择最佳模型"""
        best_score = 0.0
        best_model_name = None

        for model_name, results in self.cv_results.items():
            if results['mean_score'] > best_score:
                best_score = results['mean_score']
                best_model_name = model_name

        self.best_model_name = best_model_name
        self.best_score = best_score
        self.best_model = self.models[best_model_name]

        print("\n" + "=" * 50)
        print(f"最佳模型: {best_model_name}")
        print(f"交叉验证准确率: {best_score:.4f}")
        print("=" * 50)

    def save_model(
        self,
        model_name: Optional[str] = None,
        filename: Optional[str] = None
    ) -> str:
        """
        保存模型到文件

        Args:
            model_name: 要保存的模型名称，如果为None则保存最佳模型
            filename: 保存文件名，如果为None则自动生成

        Returns:
            保存的文件路径
        """
        if model_name is None:
            model = self.best_model
            model_name = self.best_model_name
        else:
            model = self.models.get(model_name)

        if model is None:
            raise ValueError(f"模型 {model_name} 未找到")

        if filename is None:
            filename = f"{model_name.lower()}_model.pkl"

        filepath = os.path.join(self.model_dir, filename)

        # 保存模型
        with open(filepath, 'wb') as f:
            pickle.dump(model, f)

        print(f"模型已保存: {filepath}")

        return filepath

    def save_all_models(self) -> list:
        """
        保存所有训练好的模型

        Returns:
            保存的文件路径列表
        """
        saved_paths = []

        for model_name in self.models.keys():
            filepath = self.save_model(model_name)
            saved_paths.append(filepath)

        return saved_paths

    def get_model_comparison(self) -> str:
        """
        获取模型对比信息（格式化字符串）

        Returns:
            格式化的模型对比字符串
        """
        if not self.cv_results:
            return "暂无模型对比数据"

        lines = []
        lines.append("\n" + "=" * 70)
        lines.append("模型性能对比（交叉验证）")
        lines.append("=" * 70)
        lines.append(f"{'模型名称':<20} {'平均准确率':<15} {'标准差':<15} {'最佳':<10}")
        lines.append("-" * 70)

        # 按准确率排序
        sorted_results = sorted(
            self.cv_results.items(),
            key=lambda x: x[1]['mean_score'],
            reverse=True
        )

        for model_name, results in sorted_results:
            mean_score = results['mean_score']
            std_score = results['std_score']
            is_best = "★" if model_name == self.best_model_name else ""

            lines.append(
                f"{model_name:<20} {mean_score:<15.4f} {std_score:<15.4f} {is_best:<10}"
            )

        lines.append("=" * 70)

        return "\n".join(lines)

    def get_model(self, model_name: Optional[str] = None) -> Any:
        """
        获取指定模型或最佳模型

        Args:
            model_name: 模型名称，如果为None则返回最佳模型

        Returns:
            模型对象
        """
        if model_name is None:
            if self.best_model is None:
                raise ValueError("没有可用的最佳模型，请先训练模型")
            return self.best_model

        if model_name not in self.models:
            raise ValueError(f"未知模型: {model_name}")

        return self.models[model_name]


if __name__ == "__main__":
    # 测试模型训练器
    from data_processor import DataProcessor

    # 准备数据
    processor = DataProcessor()
    X_train_scaled, X_test_scaled, y_train, y_test = processor.process()

    # 训练模型
    trainer = ModelTrainer()
    trainer.train_all_models(X_train_scaled, y_train)

    # 显示模型对比
    print(trainer.get_model_comparison())

    # 保存所有模型
    print("\n保存所有模型...")
    trainer.save_all_models()

    # 保存最佳模型
    print("\n保存最佳模型...")
    trainer.save_model()
