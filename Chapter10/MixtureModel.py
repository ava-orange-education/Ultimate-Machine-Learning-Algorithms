from sklearn.mixture import GaussianMixture
import numpy as np
import matplotlib.pyplot as plt

def gmm_detector(data, n_components=2, threshold=0.01):
    """
    Detect anomalies using Gaussian Mixture Models.
    
    Parameters:
    data (array-like): Input data
    n_components (int): Number of Gaussian components
    threshold (float): Log-likelihood threshold for anomalies
    
    Returns:
    array: Boolean mask where True indicates anomalies
    """
    # Reshape data for sklearn
    X = data.reshape(-1, 1)
    
    # Fit GMM
    gmm = GaussianMixture(n_components=n_components)
    gmm.fit(X)
    
    # Calculate log-likelihoods
    log_probs = gmm.score_samples(X)
    
    # Find anomalies (low likelihood points)
    anomalies = log_probs < np.percentile(log_probs, threshold * 100)
    
    return anomalies, log_probs

# Generate bimodal data with anomalies
np.random.seed(42)
data1 = np.random.normal(-3, 1, 500)
data2 = np.random.normal(3, 1, 500)
anomalies = np.random.uniform(-10, 10, 20)
bimodal_data = np.concatenate([data1, data2, anomalies])

# Detect anomalies using GMM
detected, log_probs = gmm_detector(bimodal_data)

# Plot results
plt.figure(figsize=(12, 6))
plt.subplot(2, 1, 1)
plt.scatter(range(len(bimodal_data)), bimodal_data, c=['blue' if not x else 'red' for x in detected], alpha=0.5)
plt.title('GMM Anomaly Detection on Bimodal Data')
plt.xlabel('Index')
plt.ylabel('Value')

plt.subplot(2, 1, 2)
plt.scatter(range(len(bimodal_data)), log_probs, c=['blue' if not x else 'red' for x in detected], alpha=0.5)
plt.axhline(y=np.percentile(log_probs, 1), color='r', linestyle='--', label='Log-Likelihood Threshold')
plt.title('Point Log-Likelihoods')
plt.xlabel('Index')
plt.ylabel('Log-Likelihood')
plt.tight_layout()
plt.show()

