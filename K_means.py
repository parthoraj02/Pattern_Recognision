import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def distance(point, cen):
    diff = point - cen
    return np.sqrt(np.sum(diff ** 2))


def calculate_centroid(points):
    if len(points) == 0:
        return np.zeros(points.shape[1])
    return points.mean(axis=0)



def kmeans(X, k):
    samples = X.shape[0]
    cen_s = X[:k].astype(float)
    center_id = np.full(samples, -1)


    for i in range(k):
        center_id[i] = i


    for i in range(k, samples):
        distances = [distance(X[i], c) for c in cen_s]
        nearest = np.argmin(distances)
        center_id[i] = nearest

        same_cluster = X[center_id == nearest]
        cen_s[nearest] = calculate_centroid(same_cluster)


    for i in range(samples):
        distances = [distance(X[i], c) for c in cen_s]
        center_id[i] = np.argmin(distances)

    return cen_s, center_id



def cal_wcss(X, center_id, cen_s):
    wcss = 0
    for i, c in enumerate(cen_s):
        cluster_points = X[center_id == i]
        wcss += ((cluster_points - c) ** 2).sum()
    return wcss



data = pd.read_csv("clustering_data.csv")
X = data.values


fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, k in enumerate([3, 4, 5]):
    cen_s, center_id = kmeans(X, k)

    ax = axes[idx]
    ax.scatter(X[:, 0], X[:, 1], c=center_id, cmap="viridis", s=30)
    ax.scatter(cen_s[:, 0], cen_s[:, 1], c="red", marker="X", s=200)
    ax.set_title(f"k={k}")
    ax.set_xlabel("X1")
    ax.set_ylabel("X2")

plt.tight_layout()
plt.show()



for k in [3, 4, 5]:
    cen_s, center_id = kmeans(X, k)
    wcss_value = cal_wcss(X, center_id, cen_s)
    print(f"\nFinal Centroids for k={k}:\n", cen_s)
    print(f"WCSS for k={k}: {wcss_value}")
