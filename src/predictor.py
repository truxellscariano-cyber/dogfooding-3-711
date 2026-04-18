"""
预测模块 - 提供模型加载、单样本预测和批量预测功能
"""
import os
import pickle
import numpy as np
import pandas as pd


class IrisPredictor:
    """鸢尾花预测器"""
    
    def __init__(self, model_path=None, scaler_path=None):
        self.model = None
        self.model_name = None
        self.scaler = None
        self.feature_names = [
            'sepal length (cm)',
            'sepal width (cm)',
            'petal length (cm)',
            'petal width (cm)'
        ]
        self.target_names = ['setosa', 'versicolor', 'virginica']
        
        if model_path:
            self.load_model(model_path)
        
        if scaler_path:
            self.load_scaler(scaler_path)
    
    def load_model(self, model_path):
        """加载模型"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.model_name = model_data.get('model_name', 'Unknown')
        
        print(f"已加载模型: {self.model_name}")
    
    def load_scaler(self, scaler_path):
        """加载标准化器"""
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"标准化器文件不存在: {scaler_path}")
        
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        
        print("已加载标准化器")
    
    def predict_single(self, features, return_proba=False):
        """预测单个样本"""
        if self.model is None:
            raise ValueError("请先加载模型")
        
        features = np.array(features).reshape(1, -1)
        
        if len(features[0]) != 4:
            raise ValueError(f"特征数量错误，期望4个特征，得到{len(features[0])}个")
        
        if self.scaler:
            features = self.scaler.transform(features)
        
        prediction = self.model.predict(features)[0]
        predicted_class = self.target_names[prediction]
        
        if return_proba:
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(features)[0]
                proba_dict = {
                    self.target_names[i]: float(prob)
                    for i, prob in enumerate(probabilities)
                }
                
                return {
                    'predicted_class': predicted_class,
                    'predicted_class_id': int(prediction),
                    'confidence': float(max(probabilities)),
                    'probabilities': proba_dict
                }
            else:
                return {
                    'predicted_class': predicted_class,
                    'predicted_class_id': int(prediction),
                    'confidence': None,
                    'probabilities': None
                }
        
        return predicted_class
    
    def predict_batch(self, features_list, return_proba=False):
        """批量预测"""
        if self.model is None:
            raise ValueError("请先加载模型")
        
        features_array = np.array(features_list)
        
        if features_array.ndim == 1:
            features_array = features_array.reshape(1, -1)
        
        if features_array.shape[1] != 4:
            raise ValueError(f"特征数量错误，期望4个特征，得到{features_array.shape[1]}个")
        
        if self.scaler:
            features_array = self.scaler.transform(features_array)
        
        predictions = self.model.predict(features_array)
        predicted_classes = [self.target_names[pred] for pred in predictions]
        
        if return_proba:
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(features_array)
                results = []
                
                for i, pred in enumerate(predictions):
                    proba_dict = {
                        self.target_names[j]: float(prob)
                        for j, prob in enumerate(probabilities[i])
                    }
                    
                    results.append({
                        'predicted_class': predicted_classes[i],
                        'predicted_class_id': int(pred),
                        'confidence': float(max(probabilities[i])),
                        'probabilities': proba_dict
                    })
                
                return results
            else:
                return [
                    {
                        'predicted_class': predicted_classes[i],
                        'predicted_class_id': int(pred),
                        'confidence': None,
                        'probabilities': None
                    }
                    for i, pred in enumerate(predictions)
                ]
        
        return predicted_classes
    
    def predict_from_csv(self, csv_path, output_path=None, return_proba=False):
        """从CSV文件读取数据进行批量预测"""
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV文件不存在: {csv_path}")
        
        df = pd.read_csv(csv_path)
        
        feature_columns = self.feature_names
        
        missing_columns = [col for col in feature_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"CSV文件缺少以下列: {missing_columns}")
        
        features = df[feature_columns].values
        
        predictions = self.predict_batch(features, return_proba=return_proba)
        
        if return_proba:
            df['predicted_class'] = [p['predicted_class'] for p in predictions]
            df['confidence'] = [p['confidence'] for p in predictions]
            
            for class_name in self.target_names:
                df[f'proba_{class_name}'] = [p['probabilities'][class_name] for p in predictions]
        else:
            df['predicted_class'] = predictions
        
        if output_path:
            df.to_csv(output_path, index=False)
            print(f"预测结果已保存到: {output_path}")
        
        return df
    
    def interactive_predict(self):
        """交互式预测"""
        print("\n" + "="*60)
        print("鸢尾花分类器 - 交互式预测")
        print("="*60)
        print(f"使用模型: {self.model_name}")
        print(f"\n特征顺序:")
        for i, name in enumerate(self.feature_names, 1):
            print(f"  {i}. {name}")
        
        print("\n请输入特征值（用逗号或空格分隔）:")
        print("示例: 5.1, 3.5, 1.4, 0.2 或 5.1 3.5 1.4 0.2")
        print("输入 'quit' 或 'exit' 退出\n")
        
        while True:
            try:
                user_input = input("特征值: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("\n感谢使用！")
                    break
                
                if ',' in user_input:
                    features = [float(x.strip()) for x in user_input.split(',')]
                else:
                    features = [float(x.strip()) for x in user_input.split()]
                
                if len(features) != 4:
                    print(f"错误: 需要4个特征值，您输入了{len(features)}个")
                    continue
                
                result = self.predict_single(features, return_proba=True)
                
                print("\n" + "-"*60)
                print("预测结果:")
                print("-"*60)
                print(f"预测类别: {result['predicted_class']}")
                print(f"置信度: {result['confidence']:.4f}")
                print("\n各类别概率:")
                for class_name, prob in result['probabilities'].items():
                    print(f"  {class_name}: {prob:.4f}")
                print("-"*60 + "\n")
                
            except ValueError as e:
                print(f"输入错误: {e}")
                print("请确保输入的是数字\n")
            except Exception as e:
                print(f"预测错误: {e}\n")
    
    def get_feature_names(self):
        """获取特征名称"""
        return self.feature_names
    
    def get_target_names(self):
        """获取目标类别名称"""
        return self.target_names
