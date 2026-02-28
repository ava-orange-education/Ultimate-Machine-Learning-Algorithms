import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

def pca_from_scratch(X, n_components):
    """
    Implement PCA from scratch.
    
    Parameters:
    -----------
    X : array-like, shape (n_samples, n_features)
        The input data.
    n_components : int
        Number of components to keep.
        
    Returns:
    --------
    X_transformed : array-like, shape (n_samples, n_components)
        The transformed data.
    components : array-like, shape (n_components, n_features)
        The principal components.
    explained_variance_ratio : array-like, shape (n_components,)
        The variance explained by each component.
    """
    # Step 1: Standardize the data
    X_std = (X - np.mean(X, axis=0)) / np.std(X, axis=0)
    
    # Step 2: Compute the covariance matrix
    cov_matrix = np.cov(X_std, rowvar=False)
    
    # Step 3: Compute eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    
    # Step 4: Sort eigenvectors by eigenvalues in descending order
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # Step 5: Select top k eigenvectors
    components = eigenvectors[:, :n_components]
    
    # Step 6: Project the data
    X_transformed = np.dot(X_std, components)
    
    # Calculate explained variance ratio
    explained_variance_ratio = eigenvalues[:n_components] / np.sum(eigenvalues)
    
    return X_transformed, components, explained_variance_ratio

# Load the Iris dataset for demonstration
iris = load_iris()
X = iris.data
y = iris.target

# Apply our PCA implementation
n_components = 2
X_pca, components, explained_variance_ratio = pca_from_scratch(X, n_components)

# Visualize the transformed data
plt.figure(figsize=(10, 8))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis', edgecolor='k', alpha=0.7)
plt.xlabel(f'Principal Component 1 ({explained_variance_ratio[0]:.2%} variance)')
plt.ylabel(f'Principal Component 2 ({explained_variance_ratio[1]:.2%} variance)')
plt.title('PCA of Iris Dataset')
plt.colorbar(scatter, label='Species')
plt.grid(True, alpha=0.3)
plt.show()


Figure 7.1: Principal component algorithm
# Visualize the principal components 
feature_names = iris.feature_names
plt.figure(figsize=(12, 6))

for i in range(n_components):
    plt.subplot(1, n_components, i+1)
    plt.bar(range(len(feature_names)), components[:, i])
    plt.xlabel('Features')
    plt.ylabel('Loading')
    plt.title(f'PC{i+1} ({explained_variance_ratio[i]:.2%} variance)')
    plt.xticks(range(len(feature_names)), feature_names, rotation=90)
    plt.tight_layout()

plt.show()
