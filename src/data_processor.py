"""
数据处理模块
负责数据加载、特征标准化、数据统计和数据验证
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict, Any, Optional


class DataProcessor:
    """
    鸢尾花数据集处理器

    功能：
    - 加载鸢尾花数据集
    - 特征标准化（StandardScaler）
    - 数据统计信息输出
    - 数据验证功能
    """

    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        """
        初始化数据处理器

        Args:
            test_size: 测试集比例，默认0.2（20%）
            random_state: 随机种子，保证可重复性
        """
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.feature_names = None
        self.target_names = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_scaled = None
        self.X_test_scaled = None

    def load_data(self) -> Tuple[np.ndarray, np.ndarray, list, list]:
        """
        加载鸢尾花数据集

        Returns:
            X: 特征数据
            y: 目标标签
            feature_names: 特征名称列表
            target_names: 目标类别名称列表
        """
        iris = load_iris()
        X = iris.data
        y = iris.target
        self.feature_names = list(iris.feature_names)
        self.target_names = list(iris.target_names)

        return X, y, self.feature_names, self.target_names

    def split_data(self, X: np.ndarray, y: np.ndarray) -> Tuple:
        """
        划分训练集和测试集

        Args:
            X: 特征数据
            y: 目标标签

        Returns:
            X_train, X_test, y_train, y_test: 划分后的数据集
        """
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )
        return self.X_train, self.X_test, self.y_train, self.y_test

    def fit_transform(self, X_train: Optional[np.ndarray] = None) -> np.ndarray:
        """
        拟合标准化器并转换训练数据

        Args:
            X_train: 训练数据，如果为None则使用self.X_train

        Returns:
            X_train_scaled: 标准化后的训练数据
        """
        if X_train is None:
            X_train = self.X_train

        if X_train is None:
            raise ValueError("训练数据未加载，请先调用load_data()和split_data()")

        self.X_train_scaled = self.scaler.fit_transform(X_train)
        return self.X_train_scaled

    def transform(self, X_test: Optional[np.ndarray] = None) -> np.ndarray:
        """
        使用已拟合的标准化器转换测试数据

        Args:
            X_test: 测试数据，如果为None则使用self.X_test

        Returns:
            X_test_scaled: 标准化后的测试数据
        """
        if X_test is None:
            X_test = self.X_test

        if X_test is None:
            raise ValueError("测试数据未加载，请先调用load_data()和split_data()")

        self.X_test_scaled = self.scaler.transform(X_test)
        return self.X_test_scaled

    def get_statistics(self, X: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        获取数据统计信息

        Args:
            X: 特征数据，如果为None则使用self.X_train

        Returns:
            包含统计信息的字典
        """
        if X is None:
            X = self.X_train if self.X_train is not None else self.load_data()[0]

        df = pd.DataFrame(X, columns=self.feature_names)

        stats = {
            '样本数量': len(X),
            '特征数量': X.shape[1],
            '特征名称': self.feature_names,
            '目标类别': self.target_names,
            '类别数量': len(self.target_names) if self.target_names else 3,
            '特征统计': df.describe().to_dict()
        }

        return stats

    def validate_data(self, X: np.ndarray, y: np.ndarray) -> Tuple[bool, str]:
        """
        验证数据的有效性

        Args:
            X: 特征数据
            y: 目标标签

        Returns:
            (is_valid, message): 是否有效及验证信息
        """
        # 检查数据维度
        if len(X) != len(y):
            return False, f"特征数据({len(X)})和目标标签({len(y)})长度不匹配"

        # 检查缺失值
        if np.isnan(X).any():
            nan_count = np.isnan(X).sum()
            return False, f"特征数据中存在{nan_count}个缺失值"

        if np.isnan(y).any():
            return False, "目标标签中存在缺失值"

        # 检查特征数量
        if X.shape[1] != 4:
            return False, f"特征数量应为4，实际为{X.shape[1]}"

        # 检查标签范围
        if not all(0 <= label <= 2 for label in y):
            return False, "目标标签超出有效范围(0-2)"

        return True, "数据验证通过"

    def get_data_summary(self) -> str:
        """
        获取数据摘要信息（格式化字符串）

        Returns:
            格式化的数据摘要字符串
        """
        stats = self.get_statistics()

        summary = []
        summary.append("=" * 50)
        summary.append("数据集摘要")
        summary.append("=" * 50)
        summary.append(f"样本总数: {stats['样本数量']}")
        summary.append(f"特征数量: {stats['特征数量']}")
        summary.append(f"类别数量: {stats['类别数量']}")
        summary.append(f"\n特征名称:")
        for i, name in enumerate(stats['特征名称'], 1):
            summary.append(f"  {i}. {name}")
        summary.append(f"\n目标类别:")
        for i, name in enumerate(stats['目标类别'], 1):
            summary.append(f"  {i}. {name}")

        if self.X_train is not None and self.X_test is not None:
            summary.append(f"\n数据集划分:")
            summary.append(f"  训练集: {len(self.X_train)} 样本 ({len(self.X_train)/stats['样本数量']*100:.1f}%)")
            summary.append(f"  测试集: {len(self.X_test)} 样本 ({len(self.X_test)/stats['样本数量']*100:.1f}%)")

        summary.append("=" * 50)

        return "\n".join(summary)

    def process(self) -> Tuple:
        """
        完整的数据处理流程

        Returns:
            X_train_scaled, X_test_scaled, y_train, y_test: 处理后的数据
        """
        # 加载数据
        X, y, _, _ = self.load_data()

        # 验证数据
        is_valid, message = self.validate_data(X, y)
        if not is_valid:
            raise ValueError(f"数据验证失败: {message}")

        # 划分数据集
        self.split_data(X, y)

        # 特征标准化
        self.fit_transform()
        self.transform()

        return self.X_train_scaled, self.X_test_scaled, self.y_train, self.y_test


if __name__ == "__main__":
    # 测试数据处理器
    processor = DataProcessor()

    # 加载和显示数据摘要
    print(processor.get_data_summary())

    # 完整处理流程
    X_train_scaled, X_test_scaled, y_train, y_test = processor.process()

    print(f"\n标准化后训练数据形状: {X_train_scaled.shape}")
    print(f"标准化后测试数据形状: {X_test_scaled.shape}")
    print(f"\n标准化前特征均值: {processor.X_train.mean(axis=0)}")
    print(f"标准化后特征均值: {X_train_scaled.mean(axis=0).round(6)}")
    print(f"标准化后特征标准差: {X_train_scaled.std(axis=0).round(6)}")
