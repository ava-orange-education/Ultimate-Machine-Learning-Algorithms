import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

def kmeans(X, k, max_iterations=100, tol=1e-4):
    # Randomly initialize centroids
    rng = np.random.RandomState(42)
    idx = rng.choice(len(X), k, replace=False)
    centroids = X[idx, :]
    
    for iteration in range(max_iterations):
    
        # Assign points to nearest centroid
        distances = np.sqrt(((X - centroids[:, np.newaxis])**2).sum(axis=2))
        labels = np.argmin(distances, axis=0)
        
        # Compute new centroids
        new_centroids = np.array([X[labels == i].mean(axis=0) for i in range(k)])
        
        # Check for convergence
        if np.all(np.sqrt(((new_centroids - centroids)**2).sum(axis=1)) < tol):
            break
            
        centroids = new_centroids
    
    return labels, centroids

# Generate synthetic data
X, y_true = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=0)

# Apply our K-Means implementation
k = 5
labels, centroids = kmeans(X, k)

# Plot the results
plt.figure(figsize=(10, 6))
for i in range(k):
    plt.scatter(X[labels == i, 0], X[labels == i, 1], label=f'Cluster {i}')
    
plt.scatter(centroids[:, 0], centroids[:, 1], s=200, c='black', marker='X', label='Centroids')
plt.title('K-Means Clustering')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()
plt.show()

