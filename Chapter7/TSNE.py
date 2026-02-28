import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.datasets import fetch_openml, load_digits
from sklearn.preprocessing import StandardScaler

# Load the MNIST dataset
mnist = fetch_openml('mnist_784', version=1)
X = mnist.data.astype('float32')
y = mnist.target.astype('int')

# Use a subset for demonstration (t-SNE can be computationally intensive)
n_samples = 5000
X_subset = X[:n_samples]
y_subset = y[:n_samples]

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_subset)

# Apply t-SNE with different perplexity values
perplexity_values = [5, 30, 50, 100]
tsne_results = {}

plt.figure(figsize=(15, 15))

for i, perplexity in enumerate(perplexity_values):
    tsne = TSNE(n_components=2, perplexity=perplexity, max_iter=1000, random_state=42)
    tsne_result = tsne.fit_transform(X_scaled)
    tsne_results[perplexity] = tsne_result
    
    plt.subplot(2, 2, i+1)
    scatter = plt.scatter(tsne_result[:, 0], tsne_result[:, 1], c=y_subset, 
                         cmap='tab10', alpha=0.7, s=30)
    plt.title(f't-SNE with Perplexity={perplexity}')
    plt.colorbar(scatter, label='Digit')
    plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

