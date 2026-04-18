import argparse
import sys
from src.data_processor import DataProcessor
from src.model_trainer import ModelTrainer
from src.evaluator import Evaluator
from src.predictor import Predictor


def print_header():
    print("\n" + "=" * 70)
    print("           鸢尾花分类器 - 增强版")
    print("=" * 70)


def train_mode():
    print_header()
    print("\n【训练模式】\n")
    
    processor = DataProcessor()
    processor.print_statistics()
    processor.print_validation_report()
    
    data = processor.process_pipeline()
    
    trainer = ModelTrainer()
    training_results = trainer.training_pipeline(
        data['X_train_scaled'], data['y_train']
    )
    
    evaluator = Evaluator(data['target_names'])
    evaluator.evaluation_pipeline(
        training_results['models'],
        data['X_test_scaled'],
        data['y_test'],
        processor.df,
        data['feature_names']
    )
    
    print("\n训练完成！模型已保存到 data/ 目录")


def evaluate_mode():
    print_header()
    print("\n【评估模式】\n")
    
    processor = DataProcessor()
    data = processor.process_pipeline()
    
    evaluator = Evaluator(data['target_names'])
    trainer = ModelTrainer()
    
    models = {}
    model_names = ['logistic_regression', 'svm', 'random_forest']
    display_names = ['Logistic Regression', 'SVM', 'Random Forest']
    
    try:
        for model_name, display_name in zip(model_names, display_names):
            models[display_name] = trainer.load_model(f'data/{model_name}.pkl')
    except FileNotFoundError as e:
        print(f"错误: {e}")
        print("请先运行 --mode train 训练模型")
        return
    
    evaluator.evaluation_pipeline(
        models,
        data['X_test_scaled'],
        data['y_test'],
        processor.df,
        data['feature_names']
    )


def predict_mode(features_str):
    print_header()
    print("\n【预测模式】\n")
    
    predictor = Predictor()
    
    try:
        predictor.load_model('best_model')
    except FileNotFoundError as e:
        print(f"错误: {e}")
        return
    
    processor = DataProcessor()
    processor.process_pipeline()
    predictor.load_scaler(processor.scaler)
    
    if features_str:
        try:
            features = [float(x.strip()) for x in features_str.split(',')]
            result = predictor.predict_single(features)
            predictor.print_prediction_result(result, features)
        except Exception as e:
            print(f"错误: {str(e)}")
    else:
        predictor.interactive_predict()


def visualize_mode():
    print_header()
    print("\n【可视化模式】\n")
    
    processor = DataProcessor()
    data = processor.process_pipeline()
    
    evaluator = Evaluator(data['target_names'])
    trainer = ModelTrainer()
    
    models = {}
    model_names = ['logistic_regression', 'svm', 'random_forest']
    display_names = ['Logistic Regression', 'SVM', 'Random Forest']
    
    try:
        for model_name, display_name in zip(model_names, display_names):
            models[display_name] = trainer.load_model(f'data/{model_name}.pkl')
    except FileNotFoundError as e:
        print(f"错误: {e}")
        print("请先运行 --mode train 训练模型")
        return
    
    evaluator.evaluate_all_models(models, data['X_test_scaled'], data['y_test'])
    evaluator.generate_visualizations(processor.df, data['feature_names'])
    
    print("\n可视化图表已保存到 data/ 目录")


def info_mode():
    print_header()
    print("\n【项目信息】\n")
    print("鸢尾花分类器 - 增强版")
    print("-" * 50)
    print("支持的算法:")
    print("  - 逻辑回归 (Logistic Regression)")
    print("  - 支持向量机 (SVM)")
    print("  - 随机森林 (Random Forest)")
    print("\n功能特性:")
    print("  - 数据统计与验证")
    print("  - 特征标准化")
    print("  - 5折交叉验证")
    print("  - 多模型性能对比")
    print("  - 完整评估指标 (准确率/精确率/召回率/F1)")
    print("  - 混淆矩阵与可视化")
    print("  - 模型持久化")
    print("  - 单样本/批量预测")
    print("\n使用示例:")
    print("  python main.py --mode train")
    print("  python main.py --mode evaluate")
    print("  python main.py --mode predict --features 5.1,3.5,1.4,0.2")
    print("  python main.py --mode visualize")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description='鸢尾花分类器 - 增强版',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        choices=['train', 'evaluate', 'predict', 'visualize', 'info'],
        default='info',
        help='运行模式: train(训练), evaluate(评估), predict(预测), visualize(可视化), info(信息)'
    )
    
    parser.add_argument(
        '--features',
        type=str,
        help='预测用的特征值，用逗号分隔 (如: 5.1,3.5,1.4,0.2)'
    )
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        train_mode()
    elif args.mode == 'evaluate':
        evaluate_mode()
    elif args.mode == 'predict':
        predict_mode(args.features)
    elif args.mode == 'visualize':
        visualize_mode()
    elif args.mode == 'info':
        info_mode()


if __name__ == '__main__':
    main()
