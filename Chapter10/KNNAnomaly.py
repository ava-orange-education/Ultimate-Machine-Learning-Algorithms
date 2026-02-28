from sklearn.neighbors import NearestNeighbors
import numpy as np
import matplotlib.pyplot as plt

def knn_detector(data, k=5, threshold=0.9):
    """
    Detect anomalies using K-Nearest Neighbors.
    
    Parameters:
    data (array-like): Input data (must be 2D array)
    k (int): Number of neighbors
    threshold (float): Percentile threshold for anomaly scores
    
    Returns:
    array: Boolean mask where True indicates anomalies
    """
    # Ensure data is 2D
    if len(data.shape) == 1:
        data = data.reshape(-1, 1)
    
    # Fit KNN model
    nbrs = NearestNeighbors(n_neighbors=k+1).fit(data)
    
    # Find distances to k-nearest neighbors
    distances, _ = nbrs.kneighbors(data)
    
    # Use the mean distance to k neighbors as anomaly score
    # (exclude the first neighbor, which is the point itself)
    anomaly_scores = distances[:, 1:].mean(axis=1)
    
    # Find anomalies
    threshold_value = np.percentile(anomaly_scores, threshold * 100)
    anomalies = anomaly_scores > threshold_value
    
    return anomalies, anomaly_scores

# Generate 2D sample data with anomalies
np.random.seed(42)
normal_data = np.random.normal(0, 1, (1000, 2))
anomalies = np.random.uniform(-5, 5, (20, 2))
data_2d = np.vstack([normal_data, anomalies])

# Detect anomalies
detected, scores = knn_detector(data_2d, k=10, threshold=0.95)

# Plot results
plt.figure(figsize=(10, 10))
plt.scatter(data_2d[:, 0], data_2d[:, 1], c=['blue' if not x else 'red' for x in detected], alpha=0.5)
plt.title('KNN Anomaly Detection')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')

# Plot anomaly scores
plt.figure(figsize=(12, 6))
plt.scatter(range(len(scores)), sorted(scores), c='blue', alpha=0.5)
plt.axhline(y=np.percentile(scores, 95), color='r', linestyle='--', label='Threshold')
plt.title('KNN Anomaly Scores (Sorted)')
plt.xlabel('Index')
plt.ylabel('Anomaly Score')
plt.legend()
plt.grid(True)
plt.show()

plt.grid(True)
plt.show()

