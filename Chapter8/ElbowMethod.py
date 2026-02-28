
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
# Generate sample data with 4 clusters
n_samples = 500
true_n_clusters = 4
X, y = make_blobs(n_samples=n_samples, centers=true_n_clusters, 
                  cluster_std=[0.6, 0.8, 1.0, 1.2],
                  random_state=42)

# Standardize the features
X = StandardScaler().fit_transform(X)
# Visualize the dataset
plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], s=30, alpha=0.7)
plt.title('Dataset for Elbow Method Analysis')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()
# Set maximum number of clusters to test
max_k = 10
# Calculate inertia (sum of squared distances) for different k values
inertias = []
for k in range(1, max_k + 1):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X)
    inertias.append(kmeans.inertia_)
# Calculate the rate of decrease (approximate second derivative)
deltas = np.diff(inertias, 2)
# Plot elbow curve
plt.figure(figsize=(12, 7))
# Main elbow plot
plt.subplot(1, 2, 1)
plt.plot(range(1, max_k + 1), inertias, 'bo-', linewidth=2, markersize=8)
plt.title('Elbow Method for Optimal k')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Sum of Squared Distances (Inertia)')
plt.grid(True, linestyle='--', alpha=0.5)
# Add markers for potential elbows
if len(deltas) > 0:
    elbow_indices = np.where(deltas > np.mean(deltas))[0] + 2
    for i in elbow_indices:
        plt.axvline(x=i, color='r', linestyle='--', alpha=0.6, 
                   label=f'Potential elbow at k={i}' if i == elbow_indices[0] else "")
    
    if len(elbow_indices) > 0:
        plt.legend()
# Plot the rate of change (to help identify the elbow)
plt.subplot(1, 2, 2)
plt.plot(range(3, max_k + 1), np.abs(deltas), 'go-', linewidth=2, markersize=8)
plt.title('Rate of Change in Inertia')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('|Second Derivative of Inertia|')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

