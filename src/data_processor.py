"""
数据处理模块 - 包含数据加载、特征标准化、数据统计和数据验证功能
"""
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class IrisDataProcessor:
    """鸢尾花数据处理器"""
    
    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.iris = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_scaled = None
        self.X_test_scaled = None
        self.feature_names = None
        self.target_names = None
        
    def load_data(self):
        """加载鸢尾花数据集"""
        self.iris = load_iris()
        X = self.iris.data
        y = self.iris.target
        self.feature_names = self.iris.feature_names
        self.target_names = self.iris.target_names
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def standardize_features(self, fit_on_train=True):
        """特征标准化"""
        if self.X_train is None:
            raise ValueError("请先调用 load_data() 加载数据")
        
        if fit_on_train:
            self.X_train_scaled = self.scaler.fit_transform(self.X_train)
            self.X_test_scaled = self.scaler.transform(self.X_test)
        else:
            self.X_train_scaled = self.scaler.transform(self.X_train)
            self.X_test_scaled = self.scaler.transform(self.X_test)
        
        return self.X_train_scaled, self.X_test_scaled
    
    def get_data_statistics(self):
        """获取数据统计信息"""
        if self.iris is None:
            raise ValueError("请先调用 load_data() 加载数据")
        
        df = pd.DataFrame(self.iris.data, columns=self.feature_names)
        df['target'] = self.iris.target
        df['target_name'] = df['target'].map(lambda x: self.target_names[x])
        
        stats = {
            'total_samples': len(self.iris.data),
            'n_features': len(self.feature_names),
            'n_classes': len(self.target_names),
            'feature_names': self.feature_names,
            'target_names': list(self.target_names),
            'train_size': len(self.X_train),
            'test_size': len(self.X_test),
            'feature_statistics': df[self.feature_names].describe().to_dict(),
            'class_distribution': df['target_name'].value_counts().to_dict()
        }
        
        return stats
    
    def print_statistics(self):
        """打印数据统计信息"""
        stats = self.get_data_statistics()
        
        print("\n" + "="*60)
        print("数据统计信息")
        print("="*60)
        print(f"总样本数: {stats['total_samples']}")
        print(f"特征数量: {stats['n_features']}")
        print(f"类别数量: {stats['n_classes']}")
        print(f"\n特征名称: {stats['feature_names']}")
        print(f"类别名称: {stats['target_names']}")
        print(f"\n训练集大小: {stats['train_size']}")
        print(f"测试集大小: {stats['test_size']}")
        
        print("\n" + "-"*60)
        print("特征统计")
        print("-"*60)
        feature_df = pd.DataFrame(stats['feature_statistics'])
        print(feature_df)
        
        print("\n" + "-"*60)
        print("类别分布")
        print("-"*60)
        for class_name, count in stats['class_distribution'].items():
            print(f"{class_name}: {count} 样本")
        print("="*60 + "\n")
    
    def validate_data(self):
        """验证数据完整性"""
        if self.iris is None:
            raise ValueError("请先调用 load_data() 加载数据")
        
        validation_results = {
            'is_valid': True,
            'errors': [],
            'warnings': []
        }
        
        if np.isnan(self.iris.data).any():
            validation_results['is_valid'] = False
            validation_results['errors'].append("数据中存在缺失值")
        
        if len(np.unique(self.iris.target)) < 2:
            validation_results['is_valid'] = False
            validation_results['errors'].append("目标变量类别数少于2")
        
        if len(self.X_train) == 0 or len(self.X_test) == 0:
            validation_results['is_valid'] = False
            validation_results['errors'].append("训练集或测试集为空")
        
        train_class_counts = np.bincount(self.y_train)
        test_class_counts = np.bincount(self.y_test)
        
        if len(train_class_counts) != len(test_class_counts):
            validation_results['warnings'].append("训练集和测试集类别数不一致")
        
        for i, (train_count, test_count) in enumerate(zip(train_class_counts, test_class_counts)):
            if train_count < 5:
                validation_results['warnings'].append(f"类别 {i} 在训练集中样本数过少 ({train_count})")
            if test_count < 2:
                validation_results['warnings'].append(f"类别 {i} 在测试集中样本数过少 ({test_count})")
        
        return validation_results
    
    def get_scaler(self):
        """获取标准化器"""
        return self.scaler
    
    def get_feature_names(self):
        """获取特征名称"""
        return self.feature_names
    
    def get_target_names(self):
        """获取目标类别名称"""
        return self.target_names
