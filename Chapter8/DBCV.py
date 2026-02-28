from scipy.spatial.distance import pdist, squareform
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons, make_blobs
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

# Generate sample data for DBSCAN
# Option 1: Two moons dataset (good for DBSCAN)
X_moons, _ = make_moons(n_samples=300, noise=0.05, random_state=42)

# Option 2: Blob clusters with varying densities
X_blobs, _ = make_blobs(n_samples=[100, 150, 50], 
                        centers=[[-4, -4], [2, 2], [4, -2]],
                        cluster_std=[0.5, 0.8, 0.3], 
                        random_state=42)

# Choose which dataset to use
X = X_moons  # Change to X_blobs to test with the other dataset

# Standardize the data
X = StandardScaler().fit_transform(X)

# Apply DBSCAN clustering
dbscan = DBSCAN(eps=0.3, min_samples=5)
labels = dbscan.fit_predict(X)

# Count number of clusters and noise points
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = list(labels).count(-1)
print(f"Estimated number of clusters: {n_clusters}")
print(f"Estimated number of noise points: {n_noise}")


# Visualize DBSCAN results
plt.figure(figsize=(10, 6))
unique_labels = set(labels)
colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_labels)))

for k, col in zip(unique_labels, colors):
    if k == -1:
        # Black used for noise
        col = 'k'
    
    class_member_mask = (labels == k)
    xy = X[class_member_mask]
    plt.plot(xy[:, 0], xy[:, 1], 'o', markerfacecolor=col,
             markeredgecolor='k', markersize=6,
             label=f'Cluster {k}' if k != -1 else 'Noise')

plt.title(f'DBSCAN Clustering\nClusters: {n_clusters}, Noise Points: {n_noise}')
plt.legend()
plt.show()
# Calculate pairwise distances
dist_matrix = squareform(pdist(X))

# Calculate core distances (simplification)
unique_labels = np.unique(labels)
if -1 in unique_labels:  # Remove noise points
    unique_labels = unique_labels[unique_labels != -1]

intra_densities = []
for label in unique_labels:
    cluster_points = X[labels == label]
    if len(cluster_points) <= 1:
        continue
        
    # Simplified intra-cluster density
    cluster_dist = squareform(pdist(cluster_points))
    avg_dist = np.mean(cluster_dist)
    intra_densities.append(1 / max(avg_dist, 1e-10))

# Inter-cluster density (simplification)
inter_densities = []
for i, label_i in enumerate(unique_labels[:-1]):
    for label_j in unique_labels[i+1:]:
        points_i = X[labels == label_i]
        points_j = X[labels == label_j]
        
        # Calculate minimum distance between clusters
        min_dist = float('inf')
        for p_i in points_i:
            for p_j in points_j:
                dist = np.linalg.norm(p_i - p_j)
                min_dist = min(min_dist, dist)
                
        inter_densities.append(1 / max(min_dist, 1e-10))

# DBCV score (simplified)
if not intra_densities or not inter_densities:
    dbcv = 0
else:    
    avg_intra = np.mean(intra_densities)
    avg_inter = np.mean(inter_densities)
    dbcv = (avg_intra - avg_inter) / max(avg_intra, avg_inter)

print(f"Simplified DBCV Score: {dbcv:.4f}")

# Print intra and inter-cluster statistics
if intra_densities and inter_densities:
    print(f"\nAverage intra-cluster density: {avg_intra:.4f}")
    print(f"Average inter-cluster density: {avg_inter:.4f}")
    
    print("\nIntra-cluster densities for each cluster:")
    for i, density in enumerate(intra_densities):
        cluster_label = unique_labels[i]
        cluster_size = np.sum(labels == cluster_label)
        print(f"Cluster {cluster_label} (size: {cluster_size}): {density:.4f}")



