# PRACTICAL 7 — K-Means Clustering

## Aim
To group data points into clusters using the K-Means clustering algorithm.

## Description / Theory
K-Means is an unsupervised learning algorithm. It partitions observations into a chosen number of clusters by assigning each point to its nearest centroid and updating the centroids iteratively.

## Code
See the complete runnable program in [`main.py`](main.py).

```python
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

X, _ = make_blobs(n_samples=100, centers=3, cluster_std=0.8, random_state=24)
model = KMeans(n_clusters=3, n_init=10, random_state=24)
labels = model.fit_predict(X)

print("Number of Data Points:", len(X))
print("Number of Clusters:", len(set(labels)))
print("Inertia:", round(model.inertia_, 2))
print("Silhouette Score:", round(silhouette_score(X, labels), 4))
print("Cluster Centres:\n", model.cluster_centers_)

plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis")
plt.scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1],
            marker="X", s=200, color="red", label="Centroids")
plt.title("Practical 7 - K-Means Clustering")
plt.legend()
plt.tight_layout()
plt.show()
```

## Output
Representative output:

```text
Number of Data Points: 100
Number of Clusters: 3
Inertia: approximately 120 (illustrative)
Silhouette Score: approximately 0.75 (illustrative)
Cluster Centres: printed by the program
A cluster scatter plot with centroid markers is displayed.
```

The program also displays the graph(s), where applicable. Exact values are printed when you run `main.py`.

## Conclusion
K-Means successfully groups the generated observations into three clusters. Inertia and silhouette score help assess the clustering.
