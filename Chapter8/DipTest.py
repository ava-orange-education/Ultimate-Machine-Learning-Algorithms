import numpy as np
from diptest import diptest
from sklearn.datasets import make_blobs
from scipy.spatial.distance import pdist

def perform_dip_test(X):
    """Perform Hartigan's dip test for unimodality."""
    # For multivariate data, apply to pairwise distances
    if X.ndim > 1 and X.shape[1] > 1:
        distances = pdist(X)
        dip, pval = diptest(distances)
    else:
        dip, pval = diptest(X.ravel())
        
    print(f"Dip statistic: {dip:.4f}, p-value: {pval:.4f}")
    print(f"Interpretation: {'Multimodal' if pval < 0.05 else 'Unimodal'} distribution likely")
    
    return dip, pval

# Generate sample input data: three distinct clusters
X, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.7, random_state=42)

# Parameters for Hopkins statistic calculation
n, d = X.shape  # Get number of samples and dimensions
sampling_size = int(0.1 * n)  # Use 10% of the dataset for sampling

# Generate random points from the sample space
X_uniform = np.random.random((sampling_size, d))
X_uniform = X_uniform * (X.max(axis=0) - X.min(axis=0)) + X.min(axis=0)

perform_dip_test(X_uniform)

