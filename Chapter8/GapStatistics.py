import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_blobs

# Define the corrected gap_statistic function
def gap_statistic(X, max_k=10, n_refs=5, random_state=42):
    """Calculate Gap statistic for determining optimal number of clusters."""
    # Standardize the data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    # Calculate dispersion for different k values
    dispersion = []
    for k in range(1, max_k + 1):
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        kmeans.fit(X_scaled)
        dispersion.append(kmeans.inertia_)
    # Calculate dispersion for reference data (uniform)
    ref_dispersions = []
    # Store all reference dispersions to calculate standard deviation
    ref_dispersions_all = np.zeros((n_refs, max_k))
    
    for i in range(n_refs):
        # Generate uniform random data in the same range as X_scaled
        mins = X_scaled.min(axis=0)
        maxs = X_scaled.max(axis=0)
        X_ref = np.random.random_sample(X_scaled.shape)
        for j in range(X_scaled.shape[1]):
            X_ref[:, j] = X_ref[:, j] * (maxs[j] - mins[j]) + mins[j]
        
        # Cluster the reference data for each k
        for k in range(1, max_k + 1):
            kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
            kmeans.fit(X_ref)
            ref_dispersions_all[i, k-1] = kmeans.inertia_
    
    # Calculate mean reference dispersion for each k
    ref_dispersions = ref_dispersions_all.mean(axis=0)    
    # Calculate gap statistic
    gap = np.log(ref_dispersions) - np.log(dispersion)    
    # Calculate standard deviation correctly
    # For each k, compute the standard deviation of log(dispersion) across the reference datasets
    sdk = np.std(np.log(ref_dispersions_all), axis=0) * np.sqrt(1 + 1/n_refs)    
    # Find optimal k (smallest k such that gap[k] >= gap[k+1] - sdk[k+1])
    optimal_k = 1
    for k in range(len(gap) - 1):
        if gap[k] >= gap[k+1] - sdk[k+1]:
            optimal_k = k + 1
            break  
  
    # Plot gap statistic
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, max_k + 1), gap, 'bo-')
    plt.title('Gap Statistic for Optimal k')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Gap Statistic')
    plt.axvline(x=optimal_k, color='r', linestyle='--')
    plt.text(optimal_k + 0.1, gap[optimal_k-1] - 0.01, 
             f'Optimal k={optimal_k}', color='r')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

