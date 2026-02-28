from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs

# Generate synthetic data
X, y_true = make_blobs(n_samples=1000, centers=4, cluster_std=[1.0, 2.5, 0.5, 3.0], random_state=42)

# Apply Gaussian Mixture Model
n_components = 4
gmm = GaussianMixture(n_components=n_components, covariance_type='full', random_state=42)
gmm.fit(X)
labels = gmm.predict(X)
proba = gmm.predict_proba(X)

# Plot the results
plt.figure(figsize=(12, 10))

# Plot the cluster assignments
plt.subplot(2, 1, 1)
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', marker='o', s=25, edgecolor='k', linewidth=0.5)
plt.title('Gaussian Mixture Model Clustering')


