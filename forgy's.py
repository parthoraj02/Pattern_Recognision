import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def distance(point, cen):
    diff = point - cen
    return np.sqrt(np.sum(diff ** 2))


def nearest_centroid(X, cen_s):
    center_id = []
    for data in X:
        distances = [distance(data, c) for c in cen_s]
        center_id.append(np.argmin(distances))
    return np.array(center_id)


def calculate_centroids(X, center_id, k):
    new_centroids = []
    for cluster_id in range(k):
        cluster_points = X[center_id == cluster_id]
        new_centroid = cluster_points.mean(axis=0)
        new_centroids.append(new_centroid)
    return np.array(new_centroids)


def cal_wcss(X, center_id, cen_s):
    wcss = 0
    for i, c in enumerate(cen_s):
        cluster_points = X[center_id == i]
        wcss += ((cluster_points - c) ** 2).sum()
    return wcss

def forgy_algorithm(X, k, max_loop=100):
    rng = np.random.RandomState(40)
    indices = rng.choice(len(X), size=k, replace=False)
    cen_s = X[indices].astype(float)

    center_id = np.full(len(X), -1)
    for i in range(1, max_loop+1):
        update_center_id = nearest_centroid(X, cen_s)
        if np.array_equal(update_center_id, center_id):  # stop if no change
            break
        center_id = update_center_id
        cen_s = calculate_centroids(X, center_id, k)

    wcss = cal_wcss(X, center_id, cen_s)
    return cen_s, center_id, i, wcss


data = pd.read_csv("clustering_data.csv")
X = data.values

results = []

fig, axes = plt.subplots(1, 3, figsize=(18, 5))  # 1 row, 3 columns

for idx, k in enumerate([3, 4, 5]):
    cen_s, center_id, iters, wcss = forgy_algorithm(X, k)

    results.append({
        "k": k,
        "Centroids": cen_s,
        "Iterations": iters,
        "WCSS": wcss
    })

    ax = axes[idx]
    ax.scatter(X[:,0], X[:,1], c=center_id, cmap="plasma", s=30)
    ax.scatter(cen_s[:,0], cen_s[:,1], c="red", marker="X", s=200)
    ax.set_title(f"k={k}\nIterations={iters}, WCSS={wcss:.2f}")
    ax.set_xlabel("X1")
    ax.set_ylabel("X2")

plt.tight_layout()
plt.show()

print("\n=== Forgy’s Algorithm Results ===")
for res in results:
    print(f"\nFor k = {res['k']}:")
    print("Final Centroids:\n", res['Centroids'])
    print("Iterations to converge:", res['Iterations'])
    print("WCSS:", res['WCSS'])
