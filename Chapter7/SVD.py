import numpy as np
import matplotlib.pyplot as plt

def svd_from_scratch(X, k=None):
    """
    Implement SVD from scratch.
    
    Parameters:
    -----------
    X : array-like, shape (m, n)
        The input data.
    k : int, optional
        Number of singular values to keep.
        
    Returns:
    --------
    U : array-like, shape (m, k)
        Left singular vectors.
    S : array-like, shape (k,)
        Singular values.
    Vt : array-like, shape (k, n)
        Right singular vectors (transposed).
    """
    # Center the data
    X_centered = X - np.mean(X, axis=0)
    
    # Compute X^T * X for efficiency if m >> n
    m, n = X_centered.shape
    
    if m > n:
        # Compute right singular vectors and singular values
        XtX = np.dot(X_centered.T, X_centered)
        eigenvalues, eigenvectors = np.linalg.eigh(XtX)
        
        # Sort eigenvalues and eigenvectors in descending order
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Convert eigenvalues to singular values
        singular_values = np.sqrt(np.maximum(eigenvalues, 0))
        
        # Compute left singular vectors
        U = np.zeros((m, min(m, n)))
        for i in range(min(m, n)):
            if singular_values[i] > 1e-10:  # Avoid division by zero
                U[:, i] = np.dot(X_centered, eigenvectors[:, i]) / singular_values[i]
        
        V = eigenvectors
    else:
        # Compute left singular vectors and singular values
        XXt = np.dot(X_centered, X_centered.T)
        eigenvalues, eigenvectors = np.linalg.eigh(XXt)
        
        # Sort eigenvalues and eigenvectors in descending order
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Convert eigenvalues to singular values
        singular_values = np.sqrt(np.maximum(eigenvalues, 0))
        
        # Compute right singular vectors
        V = np.zeros((n, min(m, n)))
        for i in range(min(m, n)):
            if singular_values[i] > 1e-10:  # Avoid division by zero
                V[:, i] = np.dot(X_centered.T, eigenvectors[:, i]) / singular_values[i]
        
        U = eigenvectors
    
    # Truncate to k components if specified
    if k is not None:
        U = U[:, :k]
        singular_values = singular_values[:k]
        V = V[:, :k]
    
    return U, singular_values, V.T

# Create a simple matrix for demonstration
np.random.seed(42)
X = np.random.rand(10, 5)

# Apply our SVD implementation
U_np, S_np, Vt_np = svd_from_scratch(X)

# Reconstruct the original matrix with different numbers of components
X_centered = X - np.mean(X, axis=0)
reconstructions = []
k_values = [1, 2, 3, 4, 5]

for k in k_values:
    U_k = U_np[:, :k]
    S_k = np.diag(S_np[:k])
    Vt_k = Vt_np[:k, :]
    X_reconstructed = np.dot(U_k, np.dot(S_k, Vt_k)) + np.mean(X, axis=0)
    reconstructions.append(X_reconstructed)

# Calculate reconstruction errors
errors = [np.linalg.norm(X - X_rec, 'fro') for X_rec in reconstructions]

# Plot reconstruction errors
plt.figure(figsize=(10, 6))
plt.plot(k_values, errors, 'o-', markersize=8)
plt.xlabel('Number of Components')
plt.ylabel('Frobenius Norm Error')
plt.title('Reconstruction Error vs. Number of Components')
plt.grid(True, alpha=0.3)
plt.xticks(k_values)
plt.show()

