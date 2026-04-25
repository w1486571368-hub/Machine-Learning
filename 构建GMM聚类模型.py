import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.mixture import GaussianMixture

iris = datasets.load_iris()
x = iris.data
y = iris.target
#绘制数据样本
plt.scatter(x[:, 0], x[:, 1], c=y)
plt.title('iris数据集', size=17)
plt.show()