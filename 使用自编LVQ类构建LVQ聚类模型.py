import numpy as np
from sklearn import datasets
import matplotlib.pyplot as plt

iris = datasets.load_iris()
x = iris.data
y = iris.target
plt.scatter(x[:,0],x[:,1],c=y)
plt.rcParams['font.sans-serif']='SimHei'
plt.rcParams['axes.unicode_minus']=False
plt.title('isis是聚集')
plt.show()


#使用LVQ类构建LVQ俱来模型并获取原型向量
import LVQ
lvq = LVQ.LVQ()
lvq.fit(x, y)
vector = lvq.vector_array

fig=plt.figure(1)
plt.scatter(x[:,0],x[:,1],marker='o',c=y)
plt.scatter(vector[:.0],vector[:,1],maker='^',c='r')
plt.title('LVQ聚类原型向量')
plt.show()