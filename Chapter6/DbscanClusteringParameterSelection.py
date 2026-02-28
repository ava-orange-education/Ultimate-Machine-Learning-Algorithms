from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
# Function to plot k-distance graph to help select epsilon
def plot_k_distance(X, k):
    nbrs = NearestNeighbors(n_neighbors=k).fit(X)
    distances, indices = nbrs.kneighbors(X)
    # Sort the distances in ascending order
    distances = np.sort(distances[:, k-1])
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(distances)), distances)
    plt.xlabel('Points sorted by distance')
    plt.ylabel(f'Distance to {k}th nearest neighbor')
    plt.title(f'K-distance graph (k={k})')
    plt.grid(True, alpha=0.3)
    plt.show()    
    return distances

# Generate synthetic data
X, _ = make_moons(n_samples=300, noise=0.1, random_state=42)
X = StandardScaler().fit_transform(X)
# Plot k-distance graph to help select epsilon
k = 5  # Corresponds to min_samples parameter
distances = plot_k_distance(X, k)


# Try different values of eps
eps_values = [0.1, 0.2, 0.3, 0.5]
min_samples_values = [3, 5, 10, 20]

plt.figure(figsize=(15, 10))
plot_idx = 1
for eps in eps_values:
    for min_samples in min_samples_values:
        # Apply DBSCAN
        db = DBSCAN(eps=eps, min_samples=min_samples)
        labels = db.fit_predict(X)
        # Count clusters and noise points
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)
        # Plot
        plt.subplot(4, 4, plot_idx)
        plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', 
                    marker='o', s=25, edgecolor='k', linewidth=0.5)
        plt.title(f'eps={eps}, min_samples={min_samples}\n'
                  f'clusters: {n_clusters}, noise: {n_noise}')
        plt.xticks([])
        plt.yticks([])
        plot_idx += 1
plt.tight_layout()
plt.show()

