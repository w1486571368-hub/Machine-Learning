from sklearn import datasets
from sklearn.cluster import KMeans


iris = datasets.load_iris()
x = iris.data
y = iris.target
kmeans = KMeans(n_clusters=3, random_state=0).fit(x)
print('K均值模型为：\n',kmeans)

import matplotlib.pyplot as plt
y_pre = kmeans.predict(x)
plt.scatter(x[:,0],x[:,1],c=y)
plt.show()

plt.scatter(x[:,0],x[:,1],c=y_pre)
plt.show()
from sklearn.metrics import jaccard_score, fowlkes_mallows_score, adjusted_rand_score, davies_bouldin_score
#print('K均值聚类模型的Jaccard系数:',jaccard_score(y,y_pre))
print('K均值聚类模型的FM参数:',fowlkes_mallows_score(y,y_pre))
print('K均值聚类模型的调整Rand指数:',adjusted_rand_score(y,y_pre))
print('K均值聚类模型的DB指数:',davies_bouldin_score(x,kmeans.labels_))
