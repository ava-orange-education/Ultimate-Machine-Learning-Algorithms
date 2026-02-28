from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons, make_blobs
from sklearn.preprocessing import StandardScaler
# Generate synthetic datasets
n_samples = 1000
# Create a complex dataset with different densities and shapes
X1, y1 = make_moons(n_samples=n_samples//2, noise=0.05, random_state=42)
X2, y2 = make_blobs(n_samples=n_samples//2, centers=[[1, 1]], cluster_std=0.2, random_state=42)
X = np.vstack([X1, X2])
X = StandardScaler().fit_transform(X)

# Apply DBSCAN
db = DBSCAN(eps=0.3, min_samples=5)
labels = db.fit_predict(X)
# Number of clusters (excluding noise points which are labeled as -1)
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = list(labels).count(-1)

print(f'Estimated number of clusters: {n_clusters}')
print(f'Estimated number of noise points: {n_noise}')
# Plot the results
plt.figure(figsize=(10, 6))
unique_labels = set(labels)
colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_labels)))
for k, col in zip(unique_labels, colors):
    if k == -1:
        # Black used for noise
        col = 'k'
        markersize = 6
    else:
        markersize = 10
 
    class_member_mask = (labels == k)
    xy = X[class_member_mask]
    plt.scatter(xy[:, 0], xy[:, 1], c=[col], marker='o', s=markersize, label=f'Cluster {k}' if k != -1 else 'Noise')
plt.title(f'DBSCAN Clustering (clusters: {n_clusters}, noise: {n_noise})')
plt.legend()
plt.show()

