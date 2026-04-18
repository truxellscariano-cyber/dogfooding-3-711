import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class DataProcessor:
    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_scaled = None
        self.X_test_scaled = None
        self.feature_names = None
        self.target_names = None
        self.df = None

    def load_data(self):
        iris = load_iris()
        self.feature_names = iris.feature_names
        self.target_names = iris.target_names
        
        X = iris.data
        y = iris.target
        
        self.df = pd.DataFrame(X, columns=self.feature_names)
        self.df['target'] = y
        self.df['target_names'] = [self.target_names[t] for t in y]
        
        return X, y

    def split_data(self, X, y):
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        return self.X_train, self.X_test, self.y_train, self.y_test

    def standardize_features(self):
        if self.X_train is None or self.X_test is None:
            raise ValueError("请先调用 split_data() 划分数据集")
        
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        return self.X_train_scaled, self.X_test_scaled

    def get_data_statistics(self):
        if self.df is None:
            self.load_data()
        
        stats = {
            '总样本数': len(self.df),
            '特征数': len(self.feature_names),
            '类别数': len(self.target_names),
            '各类别样本数': self.df['target_names'].value_counts().to_dict(),
            '特征统计': self.df[self.feature_names].describe().to_dict()
        }
        return stats

    def print_statistics(self):
        stats = self.get_data_statistics()
        print("=" * 50)
        print("数据统计信息")
        print("=" * 50)
        print(f"总样本数: {stats['总样本数']}")
        print(f"特征数: {stats['特征数']}")
        print(f"类别数: {stats['类别数']}")
        print("\n各类别样本数:")
        for name, count in stats['各类别样本数'].items():
            print(f"  - {name}: {count}")
        print("\n特征统计摘要:")
        print(self.df[self.feature_names].describe().round(3))
        print("=" * 50)

    def validate_data(self):
        if self.df is None:
            self.load_data()
        
        validation_report = {
            '缺失值检查': self.df.isnull().sum().to_dict(),
            '异常值检查': {},
            '数据类型': self.df.dtypes.to_dict()
        }
        
        for feature in self.feature_names:
            Q1 = self.df[feature].quantile(0.25)
            Q3 = self.df[feature].quantile(0.75)
            IQR = Q3 - Q1
            outliers = ((self.df[feature] < (Q1 - 1.5 * IQR)) | 
                       (self.df[feature] > (Q3 + 1.5 * IQR))).sum()
            validation_report['异常值检查'][feature] = outliers
        
        return validation_report

    def print_validation_report(self):
        report = self.validate_data()
        print("=" * 50)
        print("数据验证报告")
        print("=" * 50)
        
        print("\n缺失值检查:")
        has_missing = False
        for col, count in report['缺失值检查'].items():
            print(f"  - {col}: {count}")
            if count > 0:
                has_missing = True
        if not has_missing:
            print("  无缺失值")
        
        print("\n异常值检查 (IQR方法):")
        has_outliers = False
        for feature, count in report['异常值检查'].items():
            print(f"  - {feature}: {count} 个异常值")
            if count > 0:
                has_outliers = True
        if not has_outliers:
            print("  无异常值")
        
        print("=" * 50)

    def process_pipeline(self):
        X, y = self.load_data()
        self.split_data(X, y)
        self.standardize_features()
        
        return {
            'X_train': self.X_train,
            'X_test': self.X_test,
            'y_train': self.y_train,
            'y_test': self.y_test,
            'X_train_scaled': self.X_train_scaled,
            'X_test_scaled': self.X_test_scaled,
            'feature_names': self.feature_names,
            'target_names': self.target_names
        }
