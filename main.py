"""
鸢尾花分类器 - 主程序入口
支持多种运行模式：train, evaluate, predict, visualize
"""
import argparse
import os
import sys
from src.data_processor import IrisDataProcessor
from src.model_trainer import ModelTrainer
from src.evaluator import ModelEvaluator
from src.predictor import IrisPredictor
from src.visualizer import Visualizer


def train_mode():
    """训练模式：训练多个模型并保存最佳模型"""
    print("\n" + "="*60)
    print("训练模式")
    print("="*60)
    
    data_processor = IrisDataProcessor(test_size=0.2, random_state=42)
    
    print("\n1. 加载数据...")
    X_train, X_test, y_train, y_test = data_processor.load_data()
    
    print("\n2. 数据统计信息...")
    data_processor.print_statistics()
    
    print("\n3. 数据验证...")
    validation_results = data_processor.validate_data()
    if validation_results['is_valid']:
        print("[OK] 数据验证通过")
    else:
        print("[ERROR] 数据验证失败:")
        for error in validation_results['errors']:
            print(f"  - {error}")
        return
    
    if validation_results['warnings']:
        print("\n警告:")
        for warning in validation_results['warnings']:
            print(f"  - {warning}")
    
    print("\n4. 特征标准化...")
    X_train_scaled, X_test_scaled = data_processor.standardize_features()
    
    print("\n5. 初始化模型训练器...")
    trainer = ModelTrainer(random_state=42)
    
    print("\n6. 交叉验证评估...")
    cv_results = trainer.cross_validate_models(X_train_scaled, y_train, cv_folds=5)
    trainer.print_cv_results()
    
    print("\n7. 选择最佳模型...")
    best_model_name, best_model = trainer.select_best_model()
    print(f"最佳模型: {best_model_name}")
    
    print("\n8. 训练所有模型...")
    trained_models = trainer.train_all_models(X_train_scaled, y_train)
    
    print("\n9. 评估所有模型...")
    evaluator = ModelEvaluator(target_names=data_processor.get_target_names())
    evaluation_results = evaluator.evaluate_multiple_models(trained_models, X_test_scaled, y_test)
    
    print("\n10. 打印评估报告...")
    evaluator.print_comparison_table()
    
    print("\n11. 保存最佳模型...")
    model_path = os.path.join('data', 'best_model.pkl')
    scaler_path = os.path.join('data', 'scaler.pkl')
    
    trainer.save_model(best_model, best_model_name, model_path)
    trainer.save_scaler(data_processor.get_scaler(), scaler_path)
    
    print("\n" + "="*60)
    print("训练完成！")
    print("="*60 + "\n")


def evaluate_mode():
    """评估模式：加载已保存的模型并进行详细评估"""
    print("\n" + "="*60)
    print("评估模式")
    print("="*60)
    
    model_path = os.path.join('data', 'best_model.pkl')
    scaler_path = os.path.join('data', 'scaler.pkl')
    
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在: {model_path}")
        print("请先运行训练模式: python main.py --mode train")
        return
    
    print("\n1. 加载数据...")
    data_processor = IrisDataProcessor(test_size=0.2, random_state=42)
    X_train, X_test, y_train, y_test = data_processor.load_data()
    
    print("\n2. 特征标准化...")
    X_train_scaled, X_test_scaled = data_processor.standardize_features()
    
    print("\n3. 加载模型...")
    trainer = ModelTrainer()
    model, model_name = trainer.load_model(model_path)
    print(f"已加载模型: {model_name}")
    
    print("\n4. 详细评估...")
    evaluator = ModelEvaluator(target_names=data_processor.get_target_names())
    results = evaluator.evaluate_model(model, X_test_scaled, y_test, model_name)
    
    print("\n5. 打印详细评估报告...")
    evaluator.print_evaluation_report(model_name)
    
    print("\n6. 生成混淆矩阵可视化...")
    cm_path = os.path.join('output', 'confusion_matrix.png')
    os.makedirs('output', exist_ok=True)
    evaluator.plot_confusion_matrix(model_name, save_path=cm_path)
    
    print("\n7. 生成性能对比图...")
    perf_path = os.path.join('output', 'performance_comparison.png')
    
    trainer_cv = ModelTrainer()
    trainer_cv.cross_validate_models(X_train_scaled, y_train)
    trained_models = trainer_cv.train_all_models(X_train_scaled, y_train)
    
    evaluator_full = ModelEvaluator(target_names=data_processor.get_target_names())
    evaluator_full.evaluate_multiple_models(trained_models, X_test_scaled, y_test)
    evaluator_full.plot_model_comparison(save_path=perf_path)
    
    print("\n" + "="*60)
    print("评估完成！")
    print("="*60 + "\n")


def predict_mode(features_str=None, interactive=False):
    """预测模式：使用模型进行预测"""
    print("\n" + "="*60)
    print("预测模式")
    print("="*60)
    
    model_path = os.path.join('data', 'best_model.pkl')
    scaler_path = os.path.join('data', 'scaler.pkl')
    
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在: {model_path}")
        print("请先运行训练模式: python main.py --mode train")
        return
    
    print("\n加载模型和标准化器...")
    predictor = IrisPredictor(model_path=model_path, scaler_path=scaler_path)
    
    if interactive:
        print("\n启动交互式预测...")
        predictor.interactive_predict()
    elif features_str:
        print(f"\n预测特征: {features_str}")
        
        try:
            if ',' in features_str:
                features = [float(x.strip()) for x in features_str.split(',')]
            else:
                features = [float(x.strip()) for x in features_str.split()]
            
            if len(features) != 4:
                print(f"错误: 需要4个特征值，提供了{len(features)}个")
                return
            
            result = predictor.predict_single(features, return_proba=True)
            
            print("\n" + "-"*60)
            print("预测结果:")
            print("-"*60)
            print(f"预测类别: {result['predicted_class']}")
            print(f"置信度: {result['confidence']:.4f}")
            print("\n各类别概率:")
            for class_name, prob in result['probabilities'].items():
                print(f"  {class_name}: {prob:.4f}")
            print("-"*60)
            
        except ValueError as e:
            print(f"错误: 特征值格式不正确 - {e}")
    else:
        print("\n启动交互式预测...")
        predictor.interactive_predict()
    
    print("\n" + "="*60)
    print("预测完成！")
    print("="*60 + "\n")


def visualize_mode():
    """可视化模式：生成数据可视化图表"""
    print("\n" + "="*60)
    print("可视化模式")
    print("="*60)
    
    visualizer = Visualizer(output_dir='output')
    
    print("\n生成所有可视化图表...")
    visualizer.generate_all_plots()
    
    print("\n" + "="*60)
    print("可视化完成！")
    print("="*60 + "\n")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='鸢尾花分类器 - 支持多种运行模式',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python main.py --mode train              # 训练模型
  python main.py --mode evaluate           # 评估模型
  python main.py --mode predict            # 交互式预测
  python main.py --mode predict --features "5.1,3.5,1.4,0.2"  # 命令行预测
  python main.py --mode visualize          # 生成可视化图表
        """
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        choices=['train', 'evaluate', 'predict', 'visualize'],
        default='train',
        help='运行模式: train(训练), evaluate(评估), predict(预测), visualize(可视化)'
    )
    
    parser.add_argument(
        '--features',
        type=str,
        help='预测特征值，用逗号或空格分隔 (例如: "5.1,3.5,1.4,0.2")'
    )
    
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='启动交互式预测模式'
    )
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        train_mode()
    elif args.mode == 'evaluate':
        evaluate_mode()
    elif args.mode == 'predict':
        predict_mode(features_str=args.features, interactive=args.interactive)
    elif args.mode == 'visualize':
        visualize_mode()


if __name__ == "__main__":
    main()
