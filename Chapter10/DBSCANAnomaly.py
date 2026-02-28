from sklearn.cluster import DBSCAN
import numpy as np
import matplotlib.pyplot as plt

def dbscan_detector(data, eps=0.5, min_samples=5):
    """
    Detect anomalies using DBSCAN.
    
    Parameters:
    data (array-like): Input data (must be 2D array)
    eps (float): Maximum distance between two samples for them to be considered neighbors
    min_samples (int): Number of samples in a neighborhood for a point to be a core point
    
    Returns:
    array: Boolean mask where True indicates anomalies
    """
    # Ensure data is 2D
    if len(data.shape) == 1:
        data = data.reshape(-1, 1)
    
    # Fit DBSCAN
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(data)
    
    # Points labeled as -1 are outliers/anomalies
    anomalies = labels == -1
    
    return anomalies, labels

# Generate 2D sample data with anomalies
np.random.seed(42)
normal_data = np.random.normal(0, 1, (1000, 2))
anomalies = np.random.uniform(-5, 5, (20, 2))
data_2d = np.vstack([normal_data, anomalies])

# Detect anomalies using DBSCAN
detected, labels = dbscan_detector(data_2d, eps=0.3, min_samples=10)

# Plot results
plt.figure(figsize=(10, 10))
plt.scatter(data_2d[:, 0], data_2d[:, 1], c=['blue' if not x else 'red' for x in detected], alpha=0.5)
plt.title('DBSCAN Anomaly Detection')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.grid(True)
plt.show()

# Show the clusters
plt.figure(figsize=(10, 10))
unique_labels = np.unique(labels)
colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))
for label, color in zip(unique_labels, colors):
    if label == -1:
        # Black for noise points
        color = 'k'
    mask = labels == label
    plt.scatter(data_2d[mask, 0], data_2d[mask, 1], c=[color], alpha=0.5, label=f'Cluster {label}')
plt.title('DBSCAN Clustering')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()
plt.grid(True)
plt.show()


