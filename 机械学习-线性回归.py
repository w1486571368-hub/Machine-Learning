from sklearn.linear_model import LinearRegression
from sklearn.datasets import load_boston
from sklearn.model_selection import train_test_split
BOSTON = load_boston()
X = BOSTEN['data']
y = BOSTEN['target']
names = BOSTEN['feature_names']
x_train,x_test,y_trainy_test=train_test_split(x,y,train_size=0.2,random_state=125)
print(LinearRegression().fit(x_train,y_train))

y_pred = LinearRegression().fit(x_train,y_train).predict(x_test)
print(y_pred[:5])

from sklearn.metrics import explained_variance_score,mean_absolute_error,\
   mean_squared_error,median_absolute_error,r2_score
print(mean_absolute_error(y_test,y_pred))
print(median_absolute_error(y_test,y_pred))
print(mean_squared_error(y_test,y_pred))
print(explained_variance_score(y_test,y_pred))
print(r2_score(y_test,y_pred))
print(r2_score(y_test,y_pred))
