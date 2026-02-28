from sklearn.decomposition import TruncatedSVD
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler

# Load a dataset (e.g., MNIST)
mnist = fetch_openml('mnist_784', version=1)
X = mnist.data.astype('float32')[:1000]  # Use a subset for demonstration

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply Truncated SVD
n_components = 100
svd = TruncatedSVD(n_components=n_components, random_state=42)
X_svd = svd.fit_transform(X_scaled)

# Plot explained variance
plt.figure(figsize=(10, 6))
cumsum = np.cumsum(svd.explained_variance_ratio_)
plt.step(range(1, n_components+1), cumsum, where='mid', label='Cumulative explained variance')
plt.bar(range(1, n_components+1), svd.explained_variance_ratio_, alpha=0.5, label='Individual explained variance')
plt.xlabel('Number of Components')
plt.ylabel('Explained Variance Ratio')
plt.title('Explained Variance by SVD Components')
plt.legend(loc='best')
plt.grid(True, alpha=0.3)
plt.show()

