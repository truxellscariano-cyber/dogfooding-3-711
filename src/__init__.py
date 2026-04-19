"""
鸢尾花分类器增强版 - 模块化实现
包含数据处理、模型训练、评估和预测功能
"""

from .data_processor import DataProcessor
from .model_trainer import ModelTrainer
from .evaluator import Evaluator
from .predictor import Predictor

__all__ = ['DataProcessor', 'ModelTrainer', 'Evaluator', 'Predictor']
__version__ = '2.0.0'
