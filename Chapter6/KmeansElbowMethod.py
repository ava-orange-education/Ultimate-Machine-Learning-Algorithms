from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
import numpy as np
# Generate synthetic data
X, _ = make_blobs(n_samples=300, centers=5, cluster_std=0.60, random_state=0)
# Calculate WCSS(within cluster sum of square)  for different values of K
wcss = []
k_values = range(1, 11)
for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)  # inertia_ is the WCSS
# Plot the Elbow Method
plt.figure(figsize=(10, 6))
plt.plot(k_values, wcss, 'o-', linewidth=2)
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Within-Cluster Sum of Squares (WCSS)')
plt.title('The Elbow Method for Optimal K')
plt.grid(True, alpha=0.3)
plt.show()

