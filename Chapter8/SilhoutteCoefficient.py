from sklearn.metrics import silhouette_score, silhouette_samples
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
# Generate sample input data
n_samples = 500
n_clusters = 4
X, true_labels = make_blobs(n_samples=n_samples, centers=n_clusters, 
                            cluster_std=[0.8, 1.0, 0.6, 1.2],
                            random_state=42)

# Apply KMeans clustering
kmeans = KMeans(n_clusters=n_clusters, random_state=42)
labels = kmeans.fit_predict(X)
# Plot the clustered data
plt.figure(figsize=(8, 6))
colors = plt.cm.nipy_spectral(np.linspace(0, 1, n_clusters))
for i, color in zip(range(n_clusters), colors):
    cluster_points = X[labels == i]
    plt.scatter(cluster_points[:, 0], cluster_points[:, 1], s=30, color=color, alpha=0.7,
                label=f'Cluster {i}')
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
           s=250, marker='*', c='black', label='Centroids')
plt.title('Clustered Data')
plt.legend()
plt.show()

# Calculate overall silhouette score
sil_score = silhouette_score(X, labels)
print(f"Silhouette Score: {sil_score:.4f}")
# Individual sample silhouette coefficients
sil_samples = silhouette_samples(X, labels)
# Silhouette plot
plt.figure(figsize=(10, 6))
y_lower = 10
for i in np.unique(labels):
    if i == -1:  # Skip noise points (from DBSCAN)
        continue
    # Aggregate silhouette scores for samples in this cluster
    cluster_sil_values = sil_samples[labels == i]
    cluster_sil_values.sort()
    y_upper = y_lower + len(cluster_sil_values)
    color = plt.cm.nipy_spectral(float(i) / len(np.unique(labels)))
    plt.fill_betweenx(np.arange(y_lower, y_upper), 0, cluster_sil_values,
                      facecolor=color, edgecolor=color, alpha=0.7)
    # Label cluster number
    plt.text(-0.05, y_lower + 0.5 * len(cluster_sil_values), str(i))
    y_lower = y_upper + 10  # Add space between clusters
plt.axvline(x=sil_score, color='red', linestyle='--')  # Average score line
plt.title("Silhouette Plot")
plt.xlabel("Silhouette Coefficient Values")
plt.ylabel("Cluster")
plt.tight_layout()
plt.show()
# Print some statistics about silhouette values per cluster
print("\nSilhouette Statistics per Cluster:")
for i in np.unique(labels):
    cluster_sil = sil_samples[labels == i]
    print(f"Cluster {i}: Mean={cluster_sil.mean():.4f}, Min={cluster_sil.min():.4f}, Max={cluster_sil.max():.4f}")

