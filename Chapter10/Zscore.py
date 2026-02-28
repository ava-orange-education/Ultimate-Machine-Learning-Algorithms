import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

def z_score_detector(data, threshold=3):
    """
    Detect anomalies using Z-score method.
    
    Parameters:
    data (array-like): Input data
    threshold (float): Z-score threshold for anomalies
    
    Returns:
    array: Boolean mask where True indicates anomalies
    """
    # Calculate Z-scores
    z_scores = np.abs(stats.zscore(data))
    
    # Find anomalies
    anomalies = z_scores > threshold
    
    return anomalies

# Generate sample data with anomalies
np.random.seed(42)
normal_data = np.random.normal(0, 1, 1000)
anomalies = np.random.normal(5, 1, 10)
data = np.concatenate([normal_data, anomalies])

# Detect anomalies
detected = z_score_detector(data)

# Plot results
plt.figure(figsize=(12, 6))
plt.scatter(range(len(data)), data, c=['blue' if not x else 'red' for x in detected], alpha=0.5)
plt.axhline(y=np.mean(data) + 3*np.std(data), color='r', linestyle='--', label='Upper Threshold')
plt.axhline(y=np.mean(data) - 3*np.std(data), color='r', linestyle='--', label='Lower Threshold')
plt.title('Z-Score Anomaly Detection')
plt.xlabel('Index')
plt.ylabel('Value')
plt.legend()
plt.show()

# Print summary
print(f"Total data points: {len(data)}")
print(f"Detected anomalies: {sum(detected)}")

