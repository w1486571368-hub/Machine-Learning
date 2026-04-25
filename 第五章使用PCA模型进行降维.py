import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
#生成样本数据集
x,y = make_moons(n_samples=100, random_state=233)
plt.scatter(x[y == 0, 0], x[y == 0, 1], color='red',marker='^',alpha=0.5)
plt.scatter(x[y == 1, 0], x[y == 1, 1], color='blue',marker='o',alpha=0.5)
plt.rcParams['font.sans-serif']='SimHei'
plt.rcParams['axes.unicode_minus'] = False
plt.title("样本数据")
plt.show()

from sklearn.decomposition import PCA
pca = PCA(n_components=2)
x_pca = pca.fit_transform(x)
#绘制降维数据并与源数据进行对比
fig, ax = plt.subplots(nrows=1,ncols=2,figsize=(7,3))
ax[0].scatter(x_pca[y == 0, 0],x_pca[y == 0, 1],color='red',marker='^',alpha=0.5)
ax[0].scatter(x_pca[y == 1, 0],x_pca[y == 1, 1],color='blue',marker='o',alpha=0.5)
ax[1].scatter(x_pca[y == 0,  0], np.zeros((50, 1))+0.02,color='red',marker='^',alpha=0.5)
ax[1].scatter(x_pca[y == 1,  0], np.zeros((50, 1))-0.02,color='blue',marker='o',alpha=0.5)
ax[0].set_xlabel('X')
ax[0].set_ylabel('Y')
ax[0].set_title("样本数据")
ax[1].set_ylim([-1,1])
ax[1].set_yticks([])
ax[1].set_xlabel('X_pca')
ax[1].set_title("降维后的样本数据")
plt.tight_layout()
plt.show()

#使用KernelPCA模型进行降维
from sklearn.decomposition import KernelPCA
#使用KernelPca对样本数据进行降维
kpca = KernelPCA(n_components=2, kernel='rbf', gamma=15)
x_kpca = kpca.fit_transform(x)
#绘制降维结果并与原数据进行对比
kfig, kx = plt.subplots(nrows=1, ncols=2, figsize=(7, 3))
kx[0].scatter(x[y == 0, 0], x[y == 0, 1],color='red',marker='^',alpha=0.5)
kx[0].scatter(x[y == 1, 0], x[y == 1, 1],color='blue',marker='o',alpha=0.5)
kx[1].scatter(x_kpca[y == 0, 0],x_kpca[y == 0, 1],color ='red',marker='^',alpha=0.5)
kx[1].scatter(x_kpca[y == 1, 0],x_kpca[y == 1, 1],color ='blue',marker='o',alpha=0.5)
kx[0].set_xlabel('X')
kx[0].set_ylabel('Y')
kx[0].set_title("样本数据")
kx[1].set_ylim([-1, 1])
kx[1].set_yticks([])
kx[1].set_xlabel('X_kpca')
kx[1].set_title("降维后样本数据")
plt.tight_layout()
plt.show()
#导入数据
from sklearn import datasets
from sklearn.cluster import KMeans
#构建并训练K均值模型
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

#构建GMM聚类模型
from sklearn import datasets
from sklearn.mixture import GaussianMixture

iris = datasets.load_iris()
x = iris.data
y = iris.target
#绘制数据样本
plt.scatter(x[:, 0], x[:, 1], c=y)
plt.title('iris数据集', size=17)
plt.show()
#构建聚类模型为3的GMM模型
gmm=GaussianMixture(n_components=3, random_state=12345).fit(x)
print('GMM模型：\n',gmm)
#获取GMM聚类模型结果
gmm_pre = gmm.predict(x)
plt.scatter(x[:, 0], x[:, 1],c=gmm_pre)
plt.title('GMM聚类',size=17)
plt.show()

#from sklearn.metrics import jaccard_score, fowlkes_mallows_score, adjusted_rand_score, davies_bouldin_score
#print('GMM聚类模型的Jaccard系数：',jaccard_score(y,gmm_pre))
#print('GMM聚类模型的FM系数：',fowlkes_mallows_score(y,gmm_pre))
#print('GMM聚类模型的调整Rand指数',adjusted_rand_score(y,gmm_pre))
#print('GMM聚类模型的DB指数:',davies_bouldin_score(x, gmm_pre))
#5--6使用DBSCAN类构建密度聚类模型
from sklearn.cluster import DBSCAN
#生成两簇非凸数据
x1, y2 = datasets.make_blobs(n_samples=1000, n_features=2,
                             centers=[[1.2, 1.2]], cluster_std=[[.1]],
                             random_state=9)
#一簇对比数据
x2, y1 = datasets.make_circles(n_samples=5000, factor = .6,noise=.05)
x=np.concatenate((x1,x2))
plt.scatter(x[:, 0],x[:, 1],marker='o')
plt.show()
#生成DBSCAN模型
dbs = DBSCAN(eps=0.1,min_samples=12).fit(x)
print('DBSCAN模型：\n',dbs)
#绘制DBSCAN模型聚类结果
ds_pre = dbs.fit_predict(x)
plt.scatter(x[:, 0],x[:, 1], c=ds_pre)
plt.title('DBSCAN',size=17)
plt.show()


#5____---7777
from sklearn import datasets
from sklearn.cluster import AgglomerativeClustering
#导入数据
iris = datasets.load_iris()
x=iris.data
y=iris.target
#单链接层次聚类
clusing_ward = AgglomerativeClustering(n_clusters=3).fit(x)
print('单链接层次聚类模型为：\n',clusing_ward)
#绘制单链接聚类结果
cw_ypre = AgglomerativeClustering(n_clusters=3).fit_predict(x)
plt.scatter(x[:, 0], x[:, 1],c=cw_ypre)
plt.rcParams['font.sans-serif']='SimHei'
plt.rcParams['axes.unicode_minus'] = False
plt.title('单链接聚类',size=17)
plt.show()
#from sklearn.metrics import jaccard_score, fowlkes_mallows_score, adjusted_rand_score, davies_bouldin_score
#print('单链接层次聚类模型的Jaccard系数:', jaccard_score(y, cw_ypre))
#print('单链接层次聚类模型的FM系数：',fowlkes_mallows_score(y,cw_ypre))
#print('单链接层次聚类模型的调整Rand指数：',adjusted_rand_score(y,cw_ypre))
#print('单链接层次聚类模型的DB指数:',davies_bouldin_score(x, cw_ypre))

