import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. 读取本地CSV数据
df = pd.read_csv(r"D:\python\homework\iris.csv", header=None)

# 2. 特征和标签
X = df.iloc[:, 0:4].values
y = df.iloc[:, 4].values

# 3. 划分训练集、测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. 创建决策树模型
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# 5. 预测
y_pred = model.predict(X_test)

# 6. 评估
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("===== 决策树分类结果 =====")
print(f"准确率：{acc*100:.2f}%")
print("混淆矩阵：")
print(cm)