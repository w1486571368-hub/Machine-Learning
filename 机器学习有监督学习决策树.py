from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
cancer=load_breast_cancer()
x=cancer['data']
y=cancer['target']
x_train, x_test, y_train, y_test=train_test_split(x,y,test_size=0.2,random_state=22)
dt_model=DecisionTreeClassifier(criterion='entropy')
dt_model.fit(x_train,y_train)
print('建立的决策树模型为：\n',dt_model)

#预测测试结果
test_pre=dt_model.predict(x_test)
print('前十条记录的预测值：\n',test_pre[:10])
print('前十条记录的实际值为：\n',y_test[:10])
#求出预测准确率和混淆矩阵
from sklearn.metrics import accuracy_score,confusion_matrix
print("预测值准确率为：",accuracy_score(y_test,test_pre))
print("预测结果混淆矩阵为：\n",confusion_matrix(y_test,test_pre))
