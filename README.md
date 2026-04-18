# Iris Classifier - 鸢尾花分类器增强版

本项目是在基础机器学习项目基础上进行的功能迭代，从单一逻辑回归分类器扩展为完整的多模型机器学习框架。

## 迭代说明

本项目采用**渐进式改进**策略，在原有代码基础上扩展功能，**保留原有 `iris_classifier.py` 作为参考版本**。

### 版本对比

| 功能 | 基础版 v1.0 | 增强版 v2.0 |
|------|-------------|-------------|
| 数据加载 | ? | ? |
| 训练/测试划分 | ? (80/20) | ? (80/20, 分层抽样) |
| 特征标准化 | ? | ? |
| 数据统计信息 | ? | ? |
| 数据验证 | ? | ? |
| 逻辑回归 | ? | ? |
| SVM算法 | ? | ? |
| 随机森林 | ? | ? |
| 交叉验证 | ? | ? (5折) |
| 自动选优模型 | ? | ? |
| 模型持久化 | ? | ? |
| 准确率评估 | ? | ? |
| 精确率/召回率/F1 | ? | ? |
| 混淆矩阵 | ? | ? |
| 分类报告 | ? | ? |
| 多模型对比 | ? | ? |
| 预测接口 | ? | ? (命令行/批量) |
| 预测置信度 | ? | ? |
| 可视化分析 | ? | ? |

## 项目结构

```
.
├── data/                          # 模型和可视化结果目录
│   ├── best_model.pkl             # 最优模型文件
│   ├── logistic_regression.pkl    # 逻辑回归模型
│   ├── svm.pkl                    # SVM模型
│   ├── random_forest.pkl          # 随机森林模型
│   ├── *.png                      # 可视化图表
│   └── best_model_info.txt        # 最佳模型信息
├── src/                           # 模块化源码目录
│   ├── __init__.py
│   ├── data_processor.py          # 数据处理模块
│   ├── model_trainer.py           # 多模型训练模块
│   ├── evaluator.py               # 评估模块
│   └── predictor.py               # 预测模块
├── main.py                        # 增强版主程序入口
├── iris_classifier.py             # ? 原始基础版（保留参考）
├── requirements.txt               # 依赖列表
└── README.md                      # 项目说明
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 1. 运行原始基础版（兼容）

```bash
python iris_classifier.py
```

### 2. 运行增强版 - 训练模式（多模型对比）

```bash
python main.py --mode train
```

**功能包括：**
- 数据统计和验证
- 特征标准化
- 5折交叉验证
- 训练三种模型（逻辑回归、SVM、随机森林）
- 自动选择最佳模型
- 保存所有模型到 `data/` 目录
- 生成完整评估报告
- 生成可视化图表

### 3. 评估模式

显示所有模型的详细评估指标：

```bash
python main.py --mode evaluate
```

### 4. 预测模式

```bash
# 命令行参数方式
python main.py --mode predict --features 5.1,3.5,1.4,0.2

# 交互式方式
python main.py --mode predict
```

### 5. 可视化模式

```bash
python main.py --mode visualize
```

### 6. 查看项目信息

```bash
python main.py --mode info
```

## 模块说明

### data_processor.py
- `load_data()`: 加载鸢尾花数据集
- `split_data()`: 划分训练/测试集（分层抽样）
- `standardize_features()`: 特征标准化
- `get_data_statistics()`: 获取数据统计信息
- `validate_data()`: 数据验证（缺失值、异常值检查）

### model_trainer.py
- `initialize_models()`: 初始化三种模型
- `train_all_models()`: 训练所有模型并交叉验证
- `select_best_model()`: 自动选择最佳模型
- `save_model()`: 模型持久化
- `load_model()`: 加载模型

### evaluator.py
- `evaluate_all_models()`: 多指标评估
- `print_comparison_table()`: 模型性能对比表
- `print_classification_report()`: 详细分类报告
- `generate_visualizations()`: 生成所有可视化图表

### predictor.py
- `predict_single()`: 单样本预测
- `predict_batch()`: 批量预测
- `interactive_predict()`: 交互式预测
- `print_prediction_result()`: 格式化输出预测结果

## 典型输出示例

### 训练结果
```
============================================================
模型训练摘要
============================================================
模型名称                   平均准确率         标准差       
------------------------------------------------------------
Logistic Regression       0.9583          0.0264    
SVM                       0.9667          0.0312     [BEST]
Random Forest             0.9500          0.0167    
============================================================
```

### 预测结果
```
==================================================
预测结果
==================================================
输入特征:
  sepal length (cm): 5.1
  sepal width (cm): 3.5
  petal length (cm): 1.4
  petal width (cm): 0.2

预测类别: setosa (0)
置信度: 0.9721

各类别概率:
  setosa          0.9721
  versicolor      0.0160
  virginica       0.0119
==================================================
```

## 技术栈

- **Python**: 3.10+
- **scikit-learn**: 机器学习核心库
- **pandas**: 数据处理
- **numpy**: 数值计算
- **matplotlib/seaborn**: 数据可视化
- **joblib**: 模型序列化

## 迭代原则

1. **向后兼容**: 原有 `iris_classifier.py` 完整保留并可正常运行
2. **代码复用**: 尽可能复用原有代码中的逻辑
3. **渐进式改进**: 在原有基础上逐步添加功能
4. **清晰对比**: 明确展示迭代前后的差异
