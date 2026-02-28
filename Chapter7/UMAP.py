
import numpy as np
import matplotlib.pyplot as plt
import umap
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler

# Load and prepare data as before
mnist = fetch_openml('mnist_784', version=1)
X = mnist.data.astype('float32')
y = mnist.target.astype('int')

n_samples = 5000
X_subset = X[:n_samples]
y_subset = y[:n_samples]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_subset)

# Apply UMAP with different parameters
n_neighbors_values = [5, 15, 30, 50]
min_dist_values = [0.1, 0.5]

plt.figure(figsize=(15, 12))
plot_idx = 1

for n_neighbors in n_neighbors_values:
    for min_dist in min_dist_values:
        umap_reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=42)
        umap_result = umap_reducer.fit_transform(X_scaled)
        
        plt.subplot(len(n_neighbors_values), len(min_dist_values), plot_idx)
        scatter = plt.scatter(umap_result[:, 0], umap_result[:, 1], c=y_subset, 
                             cmap='tab10', alpha=0.7, s=30)
        plt.title(f'n_neighbors={n_neighbors}, min_dist={min_dist}')
        if plot_idx == 1:
            plt.colorbar(scatter, label='Digit')
        plt.grid(True, alpha=0.3)
        
        plot_idx += 1

plt.tight_layout()
plt.show()

