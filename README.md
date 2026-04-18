# 鸢尾花分类器 (Iris Classifier)

一个功能完整的机器学习项目，用于鸢尾花品种分类。支持多种模型训练、评估和预测。

## 项目概述

本项目在原有基础分类器基础上进行了全面的功能增强，实现了模块化设计，支持多模型对比、完整评估和可视化分析。

## 功能特性

### 核心功能
- 多模型支持：逻辑回归、支持向量机(SVM)、随机森林
- 特征标准化：使用 StandardScaler 进行特征预处理
- 交叉验证：使用 StratifiedKFold 进行模型评估
- 模型持久化：保存和加载训练好的模型
- 完整评估：准确率、精确率、召回率、F1分数、混淆矩阵
- 预测接口：支持命令行和交互式预测
- 可视化分析：特征分布、性能对比、混淆矩阵热力图

### 模块化设计
`
iris-classifier/
├── data/                    # 存放训练好的模型文件
│   ├── best_model.pkl      # 最佳模型
│   └── scaler.pkl          # 标准化器
├── src/                     # 源代码模块
│   ├── __init__.py
│   ├── data_processor.py   # 数据处理模块
│   ├── model_trainer.py    # 模型训练模块
│   ├── evaluator.py        # 评估模块
│   ├── predictor.py        # 预测模块
│   └── visualizer.py       # 可视化模块
├── output/                  # 可视化输出目录
├── main.py                  # 主程序入口
├── iris_classifier.py       # 原始版本（保留作为参考）
├── requirements.txt         # 依赖列表
└── README.md               # 项目说明
`

## 安装

### 环境要求
- Python 3.10+
- pip 包管理器

### 安装依赖

``bash
pip install -r requirements.txt
``

## 使用方法

### 1. 训练模型

训练三种模型并自动选择最佳模型：

``bash
python main.py --mode train
``

输出：
- 交叉验证结果
- 多模型性能对比
- 最佳模型保存到 data/best_model.pkl
- 标准化器保存到 data/scaler.pkl

### 2. 评估模型

加载已保存的模型进行详细评估：

``bash
python main.py --mode evaluate
``

输出：
- 详细的分类报告
- 混淆矩阵
- 性能对比图表（保存到 output/ 目录）

### 3. 预测新样本

#### 命令行预测

``bash
python main.py --mode predict --features "5.1,3.5,1.4,0.2"
``

#### 交互式预测

``bash
python main.py --mode predict
``

或

``bash
python main.py --mode predict --interactive
``

交互式预测示例：
`
特征值: 5.1, 3.5, 1.4, 0.2
预测结果:
预测类别: setosa
置信度: 0.9999

各类别概率:
  setosa: 0.9999
  versicolor: 0.0001
  virginica: 0.0000
`

### 4. 可视化分析

生成数据可视化图表：

``bash
python main.py --mode visualize
``

生成的图表（保存到 output/ 目录）：
- feature_distribution.png - 特征分布直方图
- feature_boxplot.png - 特征箱线图
- scatter_matrix.png - 散点图矩阵
- correlation_heatmap.png - 特征相关性热力图
- feature_by_class.png - 各类别特征均值对比

## 项目对比

### 迭代前（原始版本）

**功能**：
- 单一模型（逻辑回归）
- 简单的训练/测试划分
- 仅准确率评估
- 无模型持久化
- 无预测接口

**代码结构**：
- 单文件实现
- 功能耦合度高
- 缺少模块化

### 迭代后（当前版本）

**功能增强**：
- 三种模型对比（逻辑回归、SVM、随机森林）
- 特征标准化预处理
- 交叉验证评估
- 完整的评估指标（精确率、召回率、F1）
- 模型持久化
- 命令行预测接口
- 交互式预测
- 批量预测功能
- 可视化分析

**代码改进**：
- 模块化设计
- 清晰的职责分离
- 完整的文档字符串
- 错误处理机制
- 数据验证功能

## 模型性能

典型性能指标（基于交叉验证）：

| 模型 | 准确率 | 精确率 | 召回率 | F1分数 |
|------|--------|--------|--------|--------|
| LogisticRegression | ~0.97 | ~0.97 | ~0.97 | ~0.97 |
| SVM | ~0.97 | ~0.97 | ~0.97 | ~0.97 |
| RandomForest | ~0.96 | ~0.96 | ~0.96 | ~0.96 |

*注：实际结果可能因随机种子和数据划分略有差异*

## API 使用示例

### Python API

``python
from src.data_processor import IrisDataProcessor
from src.model_trainer import ModelTrainer
from src.evaluator import ModelEvaluator
from src.predictor import IrisPredictor

# 数据处理
processor = IrisDataProcessor()
X_train, X_test, y_train, y_test = processor.load_data()
X_train_scaled, X_test_scaled = processor.standardize_features()

# 模型训练
trainer = ModelTrainer()
cv_results = trainer.cross_validate_models(X_train_scaled, y_train)
best_name, best_model = trainer.select_best_model()

# 模型评估
evaluator = ModelEvaluator(target_names=processor.get_target_names())
results = evaluator.evaluate_model(best_model, X_test_scaled, y_test, best_name)

# 预测
predictor = IrisPredictor(model_path='data/best_model.pkl', scaler_path='data/scaler.pkl')
result = predictor.predict_single([5.1, 3.5, 1.4, 0.2], return_proba=True)
print(result)
``

## 数据集说明

使用经典的鸢尾花数据集（Iris Dataset）：
- **样本数量**：150
- **特征数量**：4
  - sepal length (cm) - 花萼长度
  - sepal width (cm) - 花萼宽度
  - petal length (cm) - 花瓣长度
  - petal width (cm) - 花瓣宽度
- **类别数量**：3
  - setosa - 山鸢尾
  - versicolor - 变色鸢尾
  - virginica - 维吉尼亚鸢尾

## 技术栈

- **Python**: 3.10
- **机器学习库**: scikit-learn
- **数据处理**: pandas, numpy
- **可视化**: matplotlib, seaborn
- **模型持久化**: pickle

## 开发说明

### 代码规范
- 遵循 PEP 8 编码规范
- 使用类型提示
- 完整的文档字符串
- 适当的错误处理

### 模块职责

| 模块 | 职责 |
|------|------|
| data_processor.py | 数据加载、标准化、统计、验证 |
| model_trainer.py | 模型训练、交叉验证、模型选择、持久化 |
| evaluator.py | 模型评估、指标计算、可视化 |
| predictor.py | 模型加载、预测、交互接口 |
| visualizer.py | 数据可视化、图表生成 |

## 许可证

MIT License

## 更新日志

### v2.0.0 (当前版本)
- 重构为模块化架构
- 添加多模型支持
- 实现特征标准化
- 完善评估指标
- 添加预测接口
- 实现可视化功能
- 改进文档和注释

### v1.0.0 (原始版本)
- 基础的逻辑回归分类器
- 简单的训练和评估功能
