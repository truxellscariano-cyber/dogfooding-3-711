"""
鸢尾花分类器 - 模块化版本
包含数据处理、模型训练、评估、预测和可视化功能
"""
from .data_processor import IrisDataProcessor
from .model_trainer import ModelTrainer
from .evaluator import ModelEvaluator
from .predictor import IrisPredictor
from .visualizer import Visualizer

__all__ = [
    'IrisDataProcessor',
    'ModelTrainer',
    'ModelEvaluator',
    'IrisPredictor',
    'Visualizer'
]

__version__ = '2.0.0'
