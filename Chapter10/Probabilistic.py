from scipy.stats import norm
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
def gaussian_detector(data, threshold=0.001):
    """
    Detect anomalies using Gaussian distribution.
    
    Parameters:
    data (array-like): Input data
    threshold (float): Probability threshold for anomalies
    
    Returns:
    array: Boolean mask where True indicates anomalies
    """
    # Fit Gaussian distribution
    mu, std = norm.fit(data)
    
    # Calculate probabilities
    probs = norm.pdf(data, mu, std)
    
    # Find anomalies (low probability points)
    anomalies = probs < threshold
    return anomalies, probs, mu, std

# Generate sample data with anomalies
np.random.seed(42)
normal_data = np.random.normal(0, 1, 1000)
anomalies = np.random.normal(5, 1, 10)
data = np.concatenate([normal_data, anomalies])

# Detect anomalies using Gaussian model
detected, probs, mu, std = gaussian_detector(data)
# Plot results
plt.figure(figsize=(12, 6))
plt.subplot(2, 1, 1)
plt.scatter(range(len(data)), data, c=['blue' if not x else 'red' for x in detected], alpha=0.5)
plt.title('Gaussian Anomaly Detection')
plt.xlabel('Index')
plt.ylabel('Value')
plt.subplot(2, 1, 2)
plt.scatter(range(len(data)), probs, c=['blue' if not x else 'red' for x in detected], alpha=0.5)
plt.axhline(y=0.001, color='r', linestyle='--', label='Probability Threshold')
plt.title('Point Probabilities')
plt.xlabel('Index')
plt.ylabel('Probability Density')
plt.tight_layout()
plt.show()

