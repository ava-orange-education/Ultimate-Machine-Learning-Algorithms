from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs

# Generate synthetic data
X, y = make_blobs(n_samples=150, centers=3, cluster_std=0.60, random_state=0)

# Perform hierarchical clustering with different linkages
linkages = ['single', 'complete', 'average', 'ward']
plt.figure(figsize=(15, 10))

for i, link in enumerate(linkages):
    # Compute clustering
    clustering = AgglomerativeClustering(n_clusters=3, linkage=link)
    labels = clustering.fit_predict(X)
    # Plot the clusters
    plt.subplot(2, 2, i+1)
    for label in np.unique(labels):
        plt.scatter(X[labels == label, 0], X[labels == label, 1], 
                   label=f'Cluster {label}')
        plt.title(f'Hierarchical Clustering with {link.capitalize()} Linkage')
    plt.legend()
plt.tight_layout()
plt.show()

