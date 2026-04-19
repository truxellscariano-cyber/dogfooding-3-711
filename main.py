"""
鸢尾花分类器增强版 - 主程序入口

功能：
- 训练模型（对比三种算法）
- 评估模型（显示详细指标）
- 预测新样本
- 生成可视化报告

使用示例：
    python main.py --mode train
    python main.py --mode evaluate
    python main.py --mode predict --features 5.1,3.5,1.4,0.2
    python main.py --mode visualize
    python main.py --mode interactive
"""

import argparse
import sys
import os

# 添加src目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.data_processor import DataProcessor
from src.model_trainer import ModelTrainer
from src.evaluator import Evaluator
from src.predictor import Predictor
from src.visualizer import Visualizer


def train_mode(args):
    """
    训练模式：训练所有模型并保存

    Args:
        args: 命令行参数
    """
    print("\n" + "=" * 70)
    print("鸢尾花分类器 - 模型训练模式")
    print("=" * 70)

    # 1. 数据准备
    print("\n【1/4】数据准备...")
    processor = DataProcessor(test_size=0.2, random_state=42)
    X_train_scaled, X_test_scaled, y_train, y_test = processor.process()
    print(processor.get_data_summary())

    # 2. 模型训练
    print("\n【2/4】模型训练...")
    trainer = ModelTrainer(model_dir=args.model_dir)
    cv_results = trainer.train_all_models(X_train_scaled, y_train, cv=5)

    # 显示交叉验证结果
    print(trainer.get_model_comparison())

    # 3. 模型评估
    print("\n【3/4】模型评估...")
    evaluator = Evaluator(target_names=processor.target_names)
    evaluator.evaluate_all_models(trainer.models, X_test_scaled, y_test)
    print(evaluator.get_comparison_table())

    # 4. 保存模型
    print("\n【4/4】保存模型...")
    trainer.save_all_models()
    trainer.save_model(filename="best_model.pkl")

    print("\n" + "=" * 70)
    print("训练完成！")
    print(f"最佳模型: {trainer.best_model_name}")
    print(f"交叉验证准确率: {trainer.best_score:.4f}")
    print("=" * 70)


def evaluate_mode(args):
    """
    评估模式：加载模型并显示详细评估报告

    Args:
        args: 命令行参数
    """
    print("\n" + "=" * 70)
    print("鸢尾花分类器 - 模型评估模式")
    print("=" * 70)

    # 1. 数据准备
    print("\n【1/3】数据准备...")
    processor = DataProcessor(test_size=0.2, random_state=42)
    X_train_scaled, X_test_scaled, y_train, y_test = processor.process()

    # 2. 加载模型
    print("\n【2/3】加载模型...")
    trainer = ModelTrainer(model_dir=args.model_dir)

    # 尝试加载所有已保存的模型
    model_files = {
        'LogisticRegression': 'logisticregression_model.pkl',
        'SVM': 'svm_model.pkl',
        'RandomForest': 'randomforest_model.pkl'
    }

    loaded_models = {}
    for model_name, filename in model_files.items():
        filepath = os.path.join(args.model_dir, filename)
        if os.path.exists(filepath):
            try:
                import pickle
                with open(filepath, 'rb') as f:
                    model = pickle.load(f)
                    loaded_models[model_name] = model
                    print(f"  已加载: {model_name}")
            except Exception as e:
                print(f"  加载失败 {model_name}: {e}")

    if not loaded_models:
        print("错误: 未找到已保存的模型，请先运行训练模式")
        return

    trainer.models = loaded_models

    # 3. 详细评估
    print("\n【3/3】详细评估...")
    evaluator = Evaluator(target_names=processor.target_names)

    # 评估每个模型
    for model_name, model in loaded_models.items():
        print(f"\n{'='*70}")
        print(f"评估模型: {model_name}")
        print('='*70)

        y_pred = model.predict(X_test_scaled)
        evaluator.evaluate(model_name, y_test, y_pred)

        # 显示详细报告
        print(evaluator.get_evaluation_summary(model_name))

        # 显示分类报告
        print("\n分类报告:")
        print(evaluator.get_classification_report(y_test, y_pred))

    # 显示总体对比
    print(evaluator.get_comparison_table())

    print("\n" + "=" * 70)
    print("评估完成！")
    print("=" * 70)


def predict_mode(args):
    """
    预测模式：使用训练好的模型进行预测

    Args:
        args: 命令行参数
    """
    print("\n" + "=" * 70)
    print("鸢尾花分类器 - 预测模式")
    print("=" * 70)

    # 创建预测器
    try:
        processor = DataProcessor()
        predictor = Predictor(
            model_dir=args.model_dir,
            target_names=processor.target_names,
            feature_names=processor.feature_names
        )
    except FileNotFoundError as e:
        print(f"错误: {e}")
        print("请先运行训练模式生成模型文件")
        return

    # 执行预测
    if args.features:
        # 从命令行参数获取特征
        try:
            result = predictor.predict_from_string(args.features)
            print(predictor.format_prediction_result(result))
        except ValueError as e:
            print(f"错误: {e}")
            print("请确保输入格式正确，例如: --features 5.1,3.5,1.4,0.2")
    else:
        print("错误: 请提供特征值，例如: --features 5.1,3.5,1.4,0.2")

    print("=" * 70)


def visualize_mode(args):
    """
    可视化模式：生成各种可视化图表

    Args:
        args: 命令行参数
    """
    print("\n" + "=" * 70)
    print("鸢尾花分类器 - 可视化模式")
    print("=" * 70)

    # 1. 数据准备
    print("\n【1/3】数据准备...")
    processor = DataProcessor(test_size=0.2, random_state=42)
    X, y, feature_names, target_names = processor.load_data()
    X_train_scaled, X_test_scaled, y_train, y_test = processor.process()

    # 2. 加载模型
    print("\n【2/3】加载模型...")
    trainer = ModelTrainer(model_dir=args.model_dir)

    model_files = {
        'LogisticRegression': 'logisticregression_model.pkl',
        'SVM': 'svm_model.pkl',
        'RandomForest': 'randomforest_model.pkl'
    }

    loaded_models = {}
    for model_name, filename in model_files.items():
        filepath = os.path.join(args.model_dir, filename)
        if os.path.exists(filepath):
            try:
                import pickle
                with open(filepath, 'rb') as f:
                    model = pickle.load(f)
                    loaded_models[model_name] = model
                    print(f"  已加载: {model_name}")
            except Exception as e:
                print(f"  加载失败 {model_name}: {e}")

    # 3. 生成可视化
    print("\n【3/3】生成可视化图表...")
    visualizer = Visualizer(output_dir=args.output_dir)

    # 评估模型以获取结果
    evaluator = Evaluator(target_names=target_names)
    evaluation_results = {}

    for model_name, model in loaded_models.items():
        y_pred = model.predict(X_test_scaled)
        evaluator.evaluate(model_name, y_test, y_pred)

    # 生成完整报告
    saved_paths = visualizer.create_full_report(
        X, y, feature_names, target_names,
        loaded_models, X_test_scaled, y_test,
        evaluator.evaluation_results
    )

    print("\n生成的图表文件:")
    for path in saved_paths:
        print(f"  - {path}")

    print("\n" + "=" * 70)
    print("可视化完成！")
    print("=" * 70)


def interactive_mode(args):
    """
    交互模式：提供交互式预测界面

    Args:
        args: 命令行参数
    """
    # 创建预测器
    try:
        processor = DataProcessor()
        predictor = Predictor(
            model_dir=args.model_dir,
            target_names=processor.target_names,
            feature_names=processor.feature_names
        )
        predictor.interactive_predict()
    except FileNotFoundError as e:
        print(f"错误: {e}")
        print("请先运行训练模式生成模型文件")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='鸢尾花分类器增强版 - 支持多种机器学习算法',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python main.py --mode train                    # 训练所有模型
  python main.py --mode evaluate                 # 评估模型性能
  python main.py --mode predict --features 5.1,3.5,1.4,0.2  # 预测单个样本
  python main.py --mode visualize                # 生成可视化报告
  python main.py --mode interactive              # 交互式预测
        """
    )

    parser.add_argument(
        '--mode',
        type=str,
        required=True,
        choices=['train', 'evaluate', 'predict', 'visualize', 'interactive'],
        help='运行模式: train(训练), evaluate(评估), predict(预测), visualize(可视化), interactive(交互式)'
    )

    parser.add_argument(
        '--features',
        type=str,
        help='预测模式下的特征值，格式: "5.1,3.5,1.4,0.2"（花萼长度,花萼宽度,花瓣长度,花瓣宽度）'
    )

    parser.add_argument(
        '--model-dir',
        type=str,
        default='data',
        help='模型文件保存目录（默认: data）'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default='data',
        help='可视化输出目录（默认: data）'
    )

    args = parser.parse_args()

    # 根据模式执行相应功能
    if args.mode == 'train':
        train_mode(args)
    elif args.mode == 'evaluate':
        evaluate_mode(args)
    elif args.mode == 'predict':
        predict_mode(args)
    elif args.mode == 'visualize':
        visualize_mode(args)
    elif args.mode == 'interactive':
        interactive_mode(args)


if __name__ == "__main__":
    main()
