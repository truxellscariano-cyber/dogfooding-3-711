"""
模型训练模块 - 支持多种模型训练、交叉验证和模型持久化
"""
import os
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold


class ModelTrainer:
    """模型训练器"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.cv_scores = {}
        self.best_model_name = None
        self.best_model = None
        
        self._initialize_models()
    
    def _initialize_models(self):
        """初始化所有模型"""
        self.models = {
            'LogisticRegression': LogisticRegression(
                max_iter=200,
                random_state=self.random_state
            ),
            'SVM': SVC(
                kernel='rbf',
                random_state=self.random_state,
                probability=True
            ),
            'RandomForest': RandomForestClassifier(
                n_estimators=100,
                random_state=self.random_state
            )
        }
    
    def train_single_model(self, model_name, X_train, y_train):
        """训练单个模型"""
        if model_name not in self.models:
            raise ValueError(f"未知模型: {model_name}. 可用模型: {list(self.models.keys())}")
        
        model = self.models[model_name]
        model.fit(X_train, y_train)
        
        return model
    
    def train_all_models(self, X_train, y_train):
        """训练所有模型"""
        trained_models = {}
        
        for model_name in self.models:
            print(f"训练 {model_name}...")
            trained_models[model_name] = self.train_single_model(
                model_name, X_train, y_train
            )
        
        return trained_models
    
    def cross_validate_models(self, X_train, y_train, cv_folds=5):
        """使用交叉验证评估所有模型"""
        kfold = StratifiedKFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=self.random_state
        )
        
        cv_results = {}
        
        for model_name, model in self.models.items():
            print(f"交叉验证 {model_name}...")
            scores = cross_val_score(
                model, X_train, y_train,
                cv=kfold,
                scoring='accuracy'
            )
            
            cv_results[model_name] = {
                'mean_score': scores.mean(),
                'std_score': scores.std(),
                'all_scores': scores
            }
            
            self.cv_scores[model_name] = cv_results[model_name]
        
        return cv_results
    
    def select_best_model(self, metric='mean_score'):
        """选择最佳模型"""
        if not self.cv_scores:
            raise ValueError("请先运行 cross_validate_models() 进行交叉验证")
        
        best_score = -np.inf
        best_name = None
        
        for model_name, scores in self.cv_scores.items():
            if scores[metric] > best_score:
                best_score = scores[metric]
                best_name = model_name
        
        self.best_model_name = best_name
        self.best_model = self.models[best_name]
        
        return best_name, self.best_model
    
    def save_model(self, model, model_name, filepath):
        """保存模型到文件"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'model': model,
            'model_name': model_name,
            'random_state': self.random_state
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"模型已保存到: {filepath}")
    
    def save_scaler(self, scaler, filepath):
        """保存标准化器"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(scaler, f)
        
        print(f"标准化器已保存到: {filepath}")
    
    def load_model(self, filepath):
        """从文件加载模型"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        return model_data['model'], model_data['model_name']
    
    def get_model(self, model_name):
        """获取指定模型"""
        if model_name not in self.models:
            raise ValueError(f"未知模型: {model_name}")
        
        return self.models[model_name]
    
    def get_all_models(self):
        """获取所有模型"""
        return self.models
    
    def get_cv_scores(self):
        """获取交叉验证分数"""
        return self.cv_scores
    
    def print_cv_results(self):
        """打印交叉验证结果"""
        if not self.cv_scores:
            print("尚未进行交叉验证")
            return
        
        print("\n" + "="*60)
        print("交叉验证结果")
        print("="*60)
        
        for model_name, scores in self.cv_scores.items():
            print(f"\n{model_name}:")
            print(f"  平均准确率: {scores['mean_score']:.4f} (+/- {scores['std_score']:.4f})")
            print(f"  所有分数: {scores['all_scores']}")
        
        if self.best_model_name:
            print(f"\n最佳模型: {self.best_model_name}")
        
        print("="*60 + "\n")
