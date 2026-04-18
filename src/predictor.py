import os
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler


class Predictor:
    def __init__(self, model_dir='data'):
        self.model_dir = model_dir
        self.model = None
        self.model_name = None
        self.scaler = None
        self.target_names = ['setosa', 'versicolor', 'virginica']
        self.feature_names = [
            'sepal length (cm)',
            'sepal width (cm)',
            'petal length (cm)',
            'petal width (cm)'
        ]

    def load_model(self, model_name='best_model'):
        model_path = os.path.join(self.model_dir, f'{model_name}.pkl')
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"模型文件不存在: {model_path}\n"
                f"可用模型: Logistic Regression, SVM, Random Forest, best_model\n"
                f"请先运行 --mode train 训练模型"
            )
        
        self.model = joblib.load(model_path)
        self.model_name = model_name
        print(f"已加载模型: {model_name}")
        return self.model

    def load_scaler(self, scaler):
        self.scaler = scaler

    def validate_features(self, features):
        features = np.array(features).astype(float)
        
        if features.shape[-1] != 4:
            raise ValueError(
                f"需要4个特征值，当前提供了 {features.shape[-1]} 个\n"
                f"特征顺序: {self.feature_names}"
            )
        
        return features

    def predict_single(self, features, return_prob=True):
        if self.model is None:
            raise ValueError("请先加载模型！")
        
        features = self.validate_features(features)
        features = features.reshape(1, -1)
        
        if self.scaler is not None and not isinstance(self.model, type(lambda: None)):
            model_class = str(type(self.model))
            if 'LogisticRegression' in model_class or 'SVC' in model_class:
                features = self.scaler.transform(features)
        
        prediction = self.model.predict(features)[0]
        predicted_class = self.target_names[prediction]
        
        result = {
            'prediction': int(prediction),
            'class_name': predicted_class
        }
        
        if return_prob and hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(features)[0]
            result['probabilities'] = {
                name: float(prob) for name, prob in zip(self.target_names, probabilities)
            }
            result['confidence'] = float(np.max(probabilities))
        
        return result

    def predict_batch(self, features_list, return_prob=True):
        if self.model is None:
            raise ValueError("请先加载模型！")
        
        features_array = self.validate_features(features_list)
        
        if self.scaler is not None:
            features_array = self.scaler.transform(features_array)
        
        predictions = self.model.predict(features_array)
        
        results = []
        for i, pred in enumerate(predictions):
            predicted_class = self.target_names[pred]
            result = {
                'sample_index': i,
                'features': features_array[i].tolist(),
                'prediction': int(pred),
                'class_name': predicted_class
            }
            
            if return_prob and hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(features_array[i:i+1])[0]
                result['probabilities'] = {
                    name: float(prob) for name, prob in zip(self.target_names, probabilities)
                }
                result['confidence'] = float(np.max(probabilities))
            
            results.append(result)
        
        return results

    def print_prediction_result(self, result, features=None):
        print("=" * 50)
        print("预测结果")
        print("=" * 50)
        
        if features is not None:
            print("\n输入特征:")
            for name, value in zip(self.feature_names, features):
                print(f"  {name}: {value}")
        
        print(f"\n预测类别: {result['class_name']} ({result['prediction']})")
        
        if 'confidence' in result:
            print(f"置信度: {result['confidence']:.4f}")
            print("\n各类别概率:")
            for class_name, prob in result['probabilities'].items():
                bar = '█' * int(prob * 30)
                print(f"  {class_name:<15} {bar} {prob:.4f}")
        
        print("=" * 50)

    def print_batch_results(self, results):
        print("=" * 80)
        print("批量预测结果")
        print("=" * 80)
        print(f"{'样本':<8} {'预测类别':<15} {'置信度':<10}")
        print("-" * 80)
        
        for result in results:
            confidence = result.get('confidence', 'N/A')
            conf_str = f"{confidence:.4f}" if isinstance(confidence, float) else confidence
            print(f"{result['sample_index']:<8} {result['class_name']:<15} {conf_str:<10}")
        
        print("=" * 80)

    def interactive_predict(self):
        print("\n" + "=" * 50)
        print("交互式预测模式")
        print("=" * 50)
        print("请输入以下4个特征值（用逗号分隔）:")
        print(f"特征顺序: {', '.join(self.feature_names)}")
        
        try:
            user_input = input("\n输入特征值: ").strip()
            features = [float(x.strip()) for x in user_input.split(',')]
            result = self.predict_single(features)
            self.print_prediction_result(result, features)
        except Exception as e:
            print(f"错误: {str(e)}")
