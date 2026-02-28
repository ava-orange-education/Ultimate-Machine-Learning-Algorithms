import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler
# Generate sample data with known ground truth labels
n_samples = 500
n_clusters = 4
random_state = 42
# Create dataset with overlapping clusters to demonstrate imperfect clustering
X, true_labels = make_blobs(n_samples=n_samples, centers=n_clusters,
                           cluster_std=[0.8, 1.2, 0.6, 1.0],
                           random_state=random_state)
# Scale features
X = StandardScaler().fit_transform(X)
# Apply clustering algorithm with slightly wrong number of clusters
# to create interesting BCubed metrics
wrong_n_clusters = 5  # Intentionally different from true clusters
kmeans = KMeans(n_clusters=wrong_n_clusters, random_state=random_state)
predicted_labels = kmeans.fit_predict(X)

from sklearn.metrics import adjusted_rand_score
def calculate_ari(true_labels, predicted_labels):
    """Calculate Adjusted Rand Index."""
    ari = adjusted_rand_score(true_labels, predicted_labels)
    print(f"Adjusted Rand Index: {ari:.4f}")
    return ari
calculate_ari(true_labels, predicted_labels)

from sklearn.metrics import normalized_mutual_info_score

def calculate_nmi(true_labels, predicted_labels):
    """Calculate Normalized Mutual Information."""
    nmi = normalized_mutual_info_score(true_labels, predicted_labels)
    print(f"Normalized Mutual Information: {nmi:.4f}")
    return nmi
calculate_nmi(true_labels, predicted_labels)

