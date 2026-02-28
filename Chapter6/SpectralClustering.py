from sklearn.cluster import SpectralClustering
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_circles

# Generate non-convex data (circles)
X, y = make_circles(n_samples=1000, factor=0.5, noise=0.05, random_state=42)

# Apply spectral clustering
sc = SpectralClustering(n_clusters=2, affinity='nearest_neighbors', random_state=42)
labels = sc.fit_predict(X)

# Plot the results
plt.figure(figsize=(10, 6))
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', marker='o', s=25, edgecolor='k', linewidth=0.5)
plt.title('Spectral Clustering')
plt.show()


