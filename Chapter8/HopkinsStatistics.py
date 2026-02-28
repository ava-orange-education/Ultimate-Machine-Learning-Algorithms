from sklearn.neighbors import NearestNeighbors
import numpy as np
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt

# Set random seed for reproducibility
np.random.seed(42)

# Generate sample input data: three distinct clusters
X, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.7, random_state=42)

# Visualize the data
plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], s=5)
plt.title('Input Data for Hopkins Statistic')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.show()

# Parameters for Hopkins statistic calculation
n, d = X.shape  # Get number of samples and dimensions
sampling_size = int(0.1 * n)  # Use 10% of the dataset for sampling

# Generate random points from the sample space
X_uniform = np.random.random((sampling_size, d))
X_uniform = X_uniform * (X.max(axis=0) - X.min(axis=0)) + X.min(axis=0)

# Sample points from the original data
X_sample = X[np.random.choice(n, sampling_size, replace=False)]

# Initialize nearest neighbors model with original dataset
nn = NearestNeighbors(n_neighbors=2).fit(X)

# Find distances from uniform points to their nearest neighbors in X
u_distances, _ = nn.kneighbors(X_uniform)
u_distances = u_distances[:, 1]  # Exclude self-distance

# Find distances from sampled points to their nearest neighbors in X
w_distances, _ = nn.kneighbors(X_sample)
w_distances = w_distances[:, 1]  # Exclude self-distance

# Calculate Hopkins statistic
h = sum(u_distances) / (sum(u_distances) + sum(w_distances))

print(f"Hopkins Statistic: {h:.4f}")

# Visualize both the original data and sampled points
plt.figure(figsize=(10, 8))

plt.subplot(1, 2, 1)
plt.scatter(X[:, 0], X[:, 1], s=5, color='blue', alpha=0.5, label='Original data')
plt.scatter(X_sample[:, 0], X_sample[:, 1], color='red', marker='x', 
           s=30, label='Sampled points')
plt.title('Original data with sampled points')
plt.legend()

plt.subplot(1, 2, 2)
plt.scatter(X[:, 0], X[:, 1], s=5, color='blue', alpha=0.5, label='Original data')
plt.scatter(X_uniform[:, 0], X_uniform[:, 1], color='green', marker='o', 
           s=30, label='Uniform random points')
plt.title('Original data with uniform random points')
plt.legend()

plt.tight_layout()
plt.show()



