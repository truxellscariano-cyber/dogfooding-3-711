"""
预测功能模块
提供单样本预测、批量预测和交互式预测功能
"""

import os
import pickle
import numpy as np
from typing import Union, List, Dict, Any, Optional, Tuple


class Predictor:
    """
    鸢尾花分类预测器

    功能：
    - 加载已保存的模型
    - 单样本预测
    - 批量预测
    - 交互式命令行接口
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        model_dir: str = "data",
        target_names: Optional[List[str]] = None,
        feature_names: Optional[List[str]] = None
    ):
        """
        初始化预测器

        Args:
            model_path: 模型文件路径，如果为None则自动加载最佳模型
            model_dir: 模型文件目录
            target_names: 目标类别名称列表
            feature_names: 特征名称列表
        """
        self.model_dir = model_dir
        self.target_names = target_names or ['setosa', 'versicolor', 'virginica']
        self.feature_names = feature_names or [
            'sepal length (cm)',
            'sepal width (cm)',
            'petal length (cm)',
            'petal width (cm)'
        ]
        self.model = None
        self.scaler = None

        # 加载模型
        if model_path:
            self.load_model(model_path)
        else:
            self._auto_load_model()

    def _auto_load_model(self):
        """自动加载最佳模型"""
        # 尝试加载最佳模型
        best_model_path = os.path.join(self.model_dir, "best_model.pkl")

        if os.path.exists(best_model_path):
            self.load_model(best_model_path)
            return

        # 如果没有best_model，尝试加载其他模型
        model_files = [f for f in os.listdir(self.model_dir) if f.endswith('_model.pkl')]

        if model_files:
            # 优先加载随机森林或SVM模型（通常性能更好）
            priority_models = ['randomforest_model.pkl', 'svm_model.pkl', 'logisticregression_model.pkl']
            for model_file in priority_models:
                if model_file in model_files:
                    self.load_model(os.path.join(self.model_dir, model_file))
                    return

            # 加载第一个找到的模型
            self.load_model(os.path.join(self.model_dir, model_files[0]))
        else:
            raise FileNotFoundError(f"在 {self.model_dir} 目录下未找到模型文件")

    def load_model(self, model_path: str):
        """
        从文件加载模型

        Args:
            model_path: 模型文件路径
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)

        print(f"模型已加载: {model_path}")

    def predict_single(self, features: Union[List[float], np.ndarray]) -> Dict[str, Any]:
        """
        预测单个样本

        Args:
            features: 特征值列表或数组，长度为4

        Returns:
            包含预测结果和置信度的字典
        """
        if self.model is None:
            raise ValueError("模型未加载")

        # 转换输入为numpy数组
        features = np.array(features).reshape(1, -1)

        # 验证特征维度
        if features.shape[1] != 4:
            raise ValueError(f"特征维度错误，期望4维，实际{features.shape[1]}维")

        # 预测
        prediction = self.model.predict(features)[0]
        probabilities = self.model.predict_proba(features)[0]

        # 构建结果
        result = {
            'predicted_class': int(prediction),
            'predicted_label': self.target_names[int(prediction)],
            'confidence': float(probabilities[prediction]),
            'all_probabilities': {
                self.target_names[i]: float(prob)
                for i, prob in enumerate(probabilities)
            }
        }

        return result

    def predict_batch(self, features_list: Union[List[List[float]], np.ndarray]) -> List[Dict[str, Any]]:
        """
        批量预测

        Args:
            features_list: 多个样本的特征值列表

        Returns:
            每个样本的预测结果列表
        """
        if self.model is None:
            raise ValueError("模型未加载")

        features_array = np.array(features_list)

        # 验证特征维度
        if features_array.shape[1] != 4:
            raise ValueError(f"特征维度错误，期望4维，实际{features_array.shape[1]}维")

        # 批量预测
        predictions = self.model.predict(features_array)
        probabilities = self.model.predict_proba(features_array)

        # 构建结果列表
        results = []
        for i, pred in enumerate(predictions):
            result = {
                'sample_id': i + 1,
                'predicted_class': int(pred),
                'predicted_label': self.target_names[int(pred)],
                'confidence': float(probabilities[i][pred]),
                'all_probabilities': {
                    self.target_names[j]: float(prob)
                    for j, prob in enumerate(probabilities[i])
                }
            }
            results.append(result)

        return results

    def predict_from_string(self, features_str: str) -> Dict[str, Any]:
        """
        从逗号分隔的字符串解析特征并进行预测

        Args:
            features_str: 逗号分隔的特征值字符串，如 "5.1,3.5,1.4,0.2"

        Returns:
            预测结果字典
        """
        try:
            features = [float(x.strip()) for x in features_str.split(',')]

            if len(features) != 4:
                raise ValueError(f"特征数量错误，期望4个，实际{len(features)}个")

            return self.predict_single(features)

        except ValueError as e:
            raise ValueError(f"特征解析错误: {e}")

    def format_prediction_result(self, result: Dict[str, Any]) -> str:
        """
        格式化预测结果为可读字符串

        Args:
            result: 预测结果字典

        Returns:
            格式化的结果字符串
        """
        lines = []
        lines.append("\n" + "=" * 50)
        lines.append("预测结果")
        lines.append("=" * 50)
        lines.append(f"预测类别: {result['predicted_label']}")
        lines.append(f"类别编号: {result['predicted_class']}")
        lines.append(f"置信度:   {result['confidence']:.4f}")
        lines.append("\n各类别概率:")
        lines.append("-" * 30)

        # 按概率排序
        sorted_probs = sorted(
            result['all_probabilities'].items(),
            key=lambda x: x[1],
            reverse=True
        )

        for label, prob in sorted_probs:
            bar_length = int(prob * 30)
            bar = "█" * bar_length + "░" * (30 - bar_length)
            lines.append(f"{label:<15} {bar} {prob:.4f}")

        lines.append("=" * 50)

        return "\n".join(lines)

    def interactive_predict(self):
        """交互式预测接口"""
        print("\n" + "=" * 60)
        print("鸢尾花分类器 - 交互式预测")
        print("=" * 60)
        print("\n请输入鸢尾花的4个特征值（用逗号分隔）:")
        print("特征顺序: 花萼长度, 花萼宽度, 花瓣长度, 花瓣宽度")
        print("示例: 5.1,3.5,1.4,0.2")
        print("输入 'q' 或 'quit' 退出")
        print("-" * 60)

        while True:
            try:
                user_input = input("\n特征值: ").strip()

                if user_input.lower() in ['q', 'quit', 'exit']:
                    print("感谢使用，再见！")
                    break

                if not user_input:
                    continue

                result = self.predict_from_string(user_input)
                print(self.format_prediction_result(result))

            except ValueError as e:
                print(f"错误: {e}")
                print("请确保输入4个数值，用逗号分隔")

            except KeyboardInterrupt:
                print("\n感谢使用，再见！")
                break

            except Exception as e:
                print(f"发生错误: {e}")

    def validate_features(self, features: List[float]) -> Tuple[bool, str]:
        """
        验证特征值的有效性

        Args:
            features: 特征值列表

        Returns:
            (是否有效, 验证信息)
        """
        if len(features) != 4:
            return False, f"特征数量错误，期望4个，实际{len(features)}个"

        for i, value in enumerate(features):
            if not isinstance(value, (int, float)):
                return False, f"特征{i+1}必须是数值类型"

            if value < 0:
                return False, f"特征{i+1}不能为负数"

            # 检查是否在合理范围内（鸢尾花特征的典型范围）
            typical_ranges = [
                (4.0, 8.0),   # sepal length
                (2.0, 4.5),   # sepal width
                (1.0, 7.0),   # petal length
                (0.1, 2.5)    # petal width
            ]

            min_val, max_val = typical_ranges[i]
            if not (min_val <= value <= max_val):
                print(f"警告: 特征{i+1} ({self.feature_names[i]}) 的值 {value} 超出典型范围 [{min_val}, {max_val}]")

        return True, "特征验证通过"


if __name__ == "__main__":
    # 测试预测器
    from data_processor import DataProcessor
    from model_trainer import ModelTrainer

    # 准备数据并训练模型
    processor = DataProcessor()
    X_train_scaled, X_test_scaled, y_train, y_test = processor.process()

    trainer = ModelTrainer()
    trainer.train_all_models(X_train_scaled, y_train)
    trainer.save_model(filename="best_model.pkl")

    # 创建预测器并测试
    predictor = Predictor(
        model_dir="data",
        target_names=processor.target_names,
        feature_names=processor.feature_names
    )

    # 单样本预测
    print("\n单样本预测测试:")
    sample = [5.1, 3.5, 1.4, 0.2]
    result = predictor.predict_single(sample)
    print(predictor.format_prediction_result(result))

    # 批量预测
    print("\n批量预测测试:")
    samples = [
        [5.1, 3.5, 1.4, 0.2],
        [6.2, 3.4, 5.4, 2.3],
        [5.9, 3.0, 4.2, 1.5]
    ]
    results = predictor.predict_batch(samples)
    for result in results:
        print(f"样本 {result['sample_id']}: {result['predicted_label']} (置信度: {result['confidence']:.4f})")

    # 字符串预测
    print("\n字符串预测测试:")
    result = predictor.predict_from_string("6.3,2.9,5.6,1.8")
    print(predictor.format_prediction_result(result))
