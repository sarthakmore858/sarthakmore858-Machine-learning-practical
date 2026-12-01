# PRACTICAL 9 — Principal Component Analysis (PCA)

## Aim
To reduce the dimensionality of a dataset using PCA and visualise it in two dimensions.

## Description / Theory
PCA is an unsupervised dimensionality-reduction technique. It transforms correlated features into a smaller set of principal components that retain as much variance as possible. Standardisation is applied before PCA because the features have different scales.

## Code
See the complete runnable program in [`main.py`](main.py).

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

wine = load_wine()
X, y = wine.data, wine.target
X_scaled = StandardScaler().fit_transform(X)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("Original Dataset Shape:", X.shape)
print("Reduced Dataset Shape:", X_pca.shape)
print("Explained Variance Ratio:", pca.explained_variance_ratio_.round(4))
print("Cumulative Explained Variance:", round(pca.explained_variance_ratio_.sum(), 4))
print("First Five Rows:\n", X_pca[:5].round(3))

plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap="viridis")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("Practical 9 - PCA 2D Projection")
plt.tight_layout()
plt.show()
```

## Output
Representative output:

```text
Original Dataset Shape: (178, 13)
Reduced Dataset Shape: (178, 2)
Explained Variance Ratio: printed by the program
Cumulative Explained Variance: printed by the program
First Five Rows: printed by the program
A two-dimensional PCA scatter plot is displayed.
```

The program also displays the graph(s), where applicable. Exact values are printed when you run `main.py`.

## Conclusion
PCA reduces the wine dataset from 13 features to two principal components while retaining a portion of the original data variance.
