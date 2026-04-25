from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
wine=load_wine()
data=wine.data
target=wine.target
traindata,testdata,traintarget,testtarget=\
    train_test_split(data,target,test_size=0.2,random_state=1234)
model_rf=RandomForestClassifier()
model_rf.fit(traindata,traintarget)
print("建立的随机森林模型为：\n",model_rf)


testtarget_pre=model_rf.predict(testdata)
print('前20条记录的预测值为：\n',testtarget_pre[:20])
print('前二十条记录的实际值为：\n',testtarget[:20])

from sklearn.metrics import accuracy_score, confusion_matrix
print("预测结果准确率为：",accuracy_score(testtarget,testtarget_pre))
print("预测结果混淆矩阵为：\n",confusion_matrix(testtarget,testtarget_pre))

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
wine=load_wine()
data=wine.data
target=wine.target
traindata,testdata,traintarget,testtarget= \
    train_test_split(data, target, test_size=0.2, random_state=1234)
model_gbm=GradientBoostingClassifier()
model_gbm.fit(traindata,traintarget)
print("建立的梯度提升决策树模型为：\n",model_gbm)

testtarget_pre=model_gbm.predict(testdata)
print('前二十条记录的预测值为：\n',testtarget_pre[:20])
print('前二十条记录的实际值为：\n',testtarget[:20])

from sklearn.metrics import accuracy_score,confusion_matrix
print("预测结果准确率为：",accuracy_score(testtarget,testtarget_pre))
print("预测结果混淆举行很为:\n",confusion_matrix(testtarget,testtarget_pre))

#构建stacking分类模型
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import StackingClassifier
X,y=load_iris(reture_X_y=True)
estimators = [
    ('rf',RandomForestClassifier(n_estimators=10,random_state=42)),
    ('svr',make_pipeline(standardScaler(),
                         LinearSVC(random_state=42)))
]
clf=StackingClassifier(
    estimators=estimators,final_estimaator=LogisticRegression()
)
X_train,X_test,y_train,y_test=train_test_split(
    X,y,stratify=y,random_state=42
)
#模型训练
clf.fit(X_train,y_train)
print("建立的Stacking分离欸模型为：\n",clf)