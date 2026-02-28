from sklearn.cluster import Birch
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs
# Generate synthetic data
X, y = make_blobs(n_samples=1000, centers=5, cluster_std=0.6, random_state=0)
# Apply BIRCH clustering with different threshold values
thresholds = [0.1, 0.5, 1.0, 1.5]
plt.figure(figsize=(15, 10))
for i, threshold in enumerate(thresholds):
    # Apply BIRCH clustering
    birch = Birch(n_clusters=5, threshold=threshold, branching_factor=50)
    labels = birch.fit_predict(X)
    # Plot the clusters
    plt.subplot(2, 2, i+1)
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', alpha=0.7)
    plt.title(f'BIRCH Clustering (threshold={threshold})')    
plt.tight_layout()
plt.show()

