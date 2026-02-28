from sklearn.cluster import OPTICS
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs

# Generate synthetic data with varying densities
X1, y1 = make_blobs(n_samples=200, centers=[[0, 0]], cluster_std=0.2, random_state=0)
X2, y2 = make_blobs(n_samples=200, centers=[[1.5, 1.5]], cluster_std=0.5, random_state=0)
X = np.vstack([X1, X2])

# Run OPTICS
optics = OPTICS(min_samples=10, xi=0.05, min_cluster_size=0.1)
labels = optics.fit_predict(X)

# Extract the reachability and ordering
reachability = optics.reachability_
ordering = optics.ordering_

# Plot the results
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

# OPTICS clustering result
colors = ['g.', 'r.', 'b.', 'y.', 'c.']
for k, col in zip(np.unique(labels), colors):
    if k == -1:
        col = 'k.'  # black for noise
    
    mask = (labels == k)
    ax1.plot(X[mask, 0], X[mask, 1], col, markersize=10)
    
ax1.set_title('OPTICS Clustering')


