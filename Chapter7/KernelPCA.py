from sklearn.decomposition import KernelPCA
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA 

# Generate a non-linear dataset
X, y = make_circles(n_samples=1000, noise=0.1, factor=0.2, random_state=42)

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA and Kernel PCA with different kernels
pca = PCA(n_components=2)
kpca_rbf = KernelPCA(n_components=2, kernel='rbf', gamma=10)
kpca_poly = KernelPCA(n_components=2, kernel='poly', degree=3)
kpca_sigmoid = KernelPCA(n_components=2, kernel='sigmoid')

X_pca = pca.fit_transform(X_scaled)

X_pca = pca.fit_transform(X_scaled)
X_kpca_rbf = kpca_rbf.fit_transform(X_scaled)
X_kpca_poly = kpca_poly.fit_transform(X_scaled)
X_kpca_sigmoid = kpca_sigmoid.fit_transform(X_scaled)

# Visualize the results
plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y, cmap='viridis', edgecolor='k', alpha=0.7)
plt.title('Original Data')
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 2)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis', edgecolor='k', alpha=0.7)
plt.title('Linear PCA')
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 3)
plt.scatter(X_kpca_rbf[:, 0], X_kpca_rbf[:, 1], c=y, cmap='viridis', edgecolor='k', alpha=0.7)
plt.title('Kernel PCA (RBF Kernel)')
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 4)
plt.scatter(X_kpca_poly[:, 0], X_kpca_poly[:, 1], c=y, cmap='viridis', edgecolor='k', alpha=0.7)
plt.title('Kernel PCA (Polynomial Kernel)')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

