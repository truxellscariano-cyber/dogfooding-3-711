"""
基础的鸢尾花分类器 - 使用逻辑回归模型
"""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def load_data():
    """加载鸢尾花数据集"""
    iris = load_iris()
    X = iris.data
    y = iris.target
    return train_test_split(X, y, test_size=0.2, random_state=42)


def train_model(X_train, y_train):
    """训练逻辑回归模型"""
    model = LogisticRegression(max_iter=200, random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """评估模型"""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    return accuracy


def main():
    """主函数"""
    print("加载数据...")
    X_train, X_test, y_train, y_test = load_data()

    print("训练模型...")
    model = train_model(X_train, y_train)

    print("评估模型...")
    accuracy = evaluate_model(model, X_test, y_test)

    print(f"模型准确率: {accuracy:.2f}")


if __name__ == "__main__":
    main()
