import os
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score


class ModelTrainer:
    def __init__(self, model_dir='data', random_state=42):
        self.model_dir = model_dir
        self.random_state = random_state
        self.models = {}
        self.cv_scores = {}
        self.best_model_name = None
        self.best_model = None
        
        os.makedirs(model_dir, exist_ok=True)

    def initialize_models(self):
        self.models = {
            'Logistic Regression': LogisticRegression(
                random_state=self.random_state, max_iter=1000
            ),
            'SVM': SVC(
                kernel='rbf', random_state=self.random_state, probability=True
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100, random_state=self.random_state
            )
        }
        return self.models

    def train_single_model(self, model_name, X_train, y_train):
        if model_name not in self.models:
            raise ValueError(f"未找到模型: {model_name}")
        
        model = self.models[model_name]
        model.fit(X_train, y_train)
        return model

    def train_all_models(self, X_train, y_train, cv_folds=5):
        print("=" * 50)
        print("开始训练所有模型...")
        print("=" * 50)
        
        for model_name in self.models:
            print(f"\n训练 {model_name}...")
            
            model = self.models[model_name]
            scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring='accuracy')
            self.cv_scores[model_name] = {
                'mean': np.mean(scores),
                'std': np.std(scores),
                'scores': scores
            }
            
            print(f"  交叉验证准确率: {np.mean(scores):.4f} (±{np.std(scores):.4f})")
            
            model.fit(X_train, y_train)
        
        print("\n" + "=" * 50)
        print("所有模型训练完成!")
        print("=" * 50)

    def select_best_model(self):
        best_score = -1
        for model_name, score_info in self.cv_scores.items():
            if score_info['mean'] > best_score:
                best_score = score_info['mean']
                self.best_model_name = model_name
        
        self.best_model = self.models[self.best_model_name]
        
        print(f"\n最佳模型: {self.best_model_name}")
        print(f"最佳交叉验证准确率: {best_score:.4f}")
        
        return self.best_model_name, self.best_model

    def save_model(self, model_name, model):
        model_path = os.path.join(self.model_dir, f"{model_name.lower().replace(' ', '_')}.pkl")
        joblib.dump(model, model_path)
        print(f"模型已保存到: {model_path}")
        return model_path

    def save_all_models(self):
        print("\n保存所有模型...")
        model_paths = {}
        for model_name, model in self.models.items():
            path = self.save_model(model_name, model)
            model_paths[model_name] = path
        return model_paths

    def save_best_model(self):
        if self.best_model is None:
            self.select_best_model()
        
        best_path = self.save_model('best_model', self.best_model)
        
        with open(os.path.join(self.model_dir, 'best_model_info.txt'), 'w') as f:
            f.write(f"最佳模型: {self.best_model_name}\n")
            f.write(f"交叉验证准确率: {self.cv_scores[self.best_model_name]['mean']:.4f}\n")
        
        return best_path

    def load_model(self, model_path):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        return joblib.load(model_path)

    def get_training_summary(self):
        summary = "=" * 60 + "\n"
        summary += "模型训练摘要\n"
        summary += "=" * 60 + "\n"
        summary += f"{'模型名称':<25} {'平均准确率':<15} {'标准差':<10}\n"
        summary += "-" * 60 + "\n"
        
        for model_name, score_info in self.cv_scores.items():
            marker = " [BEST]" if model_name == self.best_model_name else ""
            summary += f"{model_name:<25} {score_info['mean']:<15.4f} {score_info['std']:<10.4f}{marker}\n"
        
        summary += "=" * 60 + "\n"
        return summary

    def training_pipeline(self, X_train, y_train, cv_folds=5):
        self.initialize_models()
        self.train_all_models(X_train, y_train, cv_folds)
        self.select_best_model()
        self.save_all_models()
        self.save_best_model()
        
        print("\n" + self.get_training_summary())
        
        return {
            'models': self.models,
            'cv_scores': self.cv_scores,
            'best_model_name': self.best_model_name,
            'best_model': self.best_model
        }
