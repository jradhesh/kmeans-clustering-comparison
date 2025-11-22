import numpy as np
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score
import matplotlib.pyplot as plt

# Task 1: Generate synthetic dataset
X, _ = make_blobs(n_samples=500, centers=4, cluster_std=1.0, random_state=42)

# Task 2: Custom K-Means implementation
class CustomKMeans:
    def __init__(self, K=4, max_iters=100):
        self.K = K
        self.max_iters = max_iters

    def fit(self, X):
        # Random initialization
        self.centroids = X[np.random.choice(X.shape[0], self.K, replace=False)]
        for _ in range(self.max_iters):
            # E-step
            labels = np.argmin(np.sqrt(((X - self.centroids[:, np.newaxis])**2).sum(axis=2)), axis=0)
            # M-step
            new_centroids = np.array([X[labels == k].mean(axis=0) for k in range(self.K)])
            if np.all(self.centroids == new_centroids):
                break
            self.centroids = new_centroids
        return labels

# Task 3 & 4: Apply to scaled and original data, evaluate
custom_kmeans = CustomKMeans(K=4)
sklearn_kmeans = KMeans(n_clusters=4, init='random')

# Original data
custom_labels = custom_kmeans.fit(X)
sklearn_kmeans.fit(X)
sklearn_labels = sklearn_kmeans.labels_

print("Original Data Scores:")
print(f"Custom K-Means - Silhouette: {silhouette_score(X, custom_labels)}")
print(f"Custom K-Means - Calinski-Harabasz: {calinski_harabasz_score(X, custom_labels)}")
print(f"Sklearn K-Means - Silhouette: {silhouette_score(X, sklearn_labels)}")
