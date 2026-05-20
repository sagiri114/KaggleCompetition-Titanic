import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# 1. 读取数据
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

# 2. 选择用于预测的特征
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

# 3. X 是输入特征，y 是答案
X = train[features]
y = train["Survived"]

# test 没有 Survived，因为它就是我们要预测的
X_test = test[features]

# 4. 把文字特征转换成数字
# 例如 Sex: male/female 变成 Sex_male / Sex_female
X = pd.get_dummies(X)
X_test = pd.get_dummies(X_test)

# 5. 保证训练集和测试集的列完全一致
X, X_test = X.align(X_test, join="left", axis=1, fill_value=0)

# 6. 处理缺失值
# Age 有缺失值，用中位数填充
X["Age"] = X["Age"].fillna(X["Age"].median())
X_test["Age"] = X_test["Age"].fillna(X_test["Age"].median())

# Fare 也可能有缺失值，也用中位数填充
X["Fare"] = X["Fare"].fillna(X["Fare"].median())
X_test["Fare"] = X_test["Fare"].fillna(X_test["Fare"].median())

# 7. 创建模型
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# 8. 训练模型
model.fit(X, y)

# 9. 用训练好的模型预测测试集
pred = model.predict(X_test)

# 10. 生成 Kaggle 要求的提交文件
submission = pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Survived": pred
})

submission.to_csv("submission.csv", index=False)

print("submission.csv created!")