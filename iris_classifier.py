"""
鸢尾花分类器 - 基础版本
这是项目的原始版本，作为迭代前的参考
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def load_data():
    """加载鸢尾花数据集"""
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names
    return X, y, feature_names, target_names


def train_model(X, y):
    """训练逻辑回归模型"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test


def evaluate_model(model, X_test, y_test):
    """评估模型准确率"""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    return accuracy


def main():
    """主函数"""
    print("=" * 50)
    print("鸢尾花分类器 - 基础版本")
    print("=" * 50)

    # 加载数据
    X, y, feature_names, target_names = load_data()
    print(f"\n数据集信息:")
    print(f"  样本数量: {len(X)}")
    print(f"  特征数量: {len(feature_names)}")
    print(f"  类别数量: {len(target_names)}")
    print(f"  特征名称: {feature_names}")
    print(f"  目标类别: {target_names}")

    # 训练模型
    model, X_train, X_test, y_train, y_test = train_model(X, y)
    print(f"\n训练集大小: {len(X_train)}")
    print(f"测试集大小: {len(X_test)}")

    # 评估模型
    accuracy = evaluate_model(model, X_test, y_test)
    print(f"\n模型准确率: {accuracy:.4f}")

    print("\n" + "=" * 50)
    print("基础版本运行完成")
    print("=" * 50)


if __name__ == "__main__":
    main()
