import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

def modified_z_score_detector(data, threshold=3.5):
    """
    Detect anomalies using Modified Z-score method.
    
    Parameters:
    data (array-like): Input data
    threshold (float): Modified Z-score threshold for anomalies
    
    Returns:
    array: Boolean mask where True indicates anomalies
    """
    # Calculate median and MAD
    median = np.median(data)
    mad = np.median(np.abs(data - median))
   
    # Avoid division by zero
    if mad == 0:
        mad = np.mean(np.abs(data - median)) or 1
    # Calculate modified Z-scores
    modified_z_scores = 0.6745 * np.abs(data - median) / mad
   #Here The constant 0.6745 is the 0.75 quantile of the standard normal distribution

    # Find anomalies
    anomalies = modified_z_scores > threshold
    return anomalies

# Generate sample data with anomalies
np.random.seed(42)
normal_data = np.random.normal(0, 1, 1000)
anomalies = np.random.normal(5, 1, 10)
data = np.concatenate([normal_data, anomalies])

# Detect anomalies using modified Z-score
detected = modified_z_score_detector(data)

# Plot results
plt.figure(figsize=(12, 6))
plt.scatter(range(len(data)), data, c=['blue' if not x else 'red' for x in detected], alpha=0.5)
median = np.median(data)
mad = np.median(np.abs(data - median))
plt.axhline(y=median + (3.5 * mad / 0.6745), color='r', linestyle='--', label='Upper Threshold')
plt.axhline(y=median - (3.5 * mad / 0.6745), color='r', linestyle='--', label='Lower Threshold')
plt.title('Modified Z-Score Anomaly Detection')
plt.xlabel('Index')
plt.ylabel('Value')
plt.legend()
plt.show()

