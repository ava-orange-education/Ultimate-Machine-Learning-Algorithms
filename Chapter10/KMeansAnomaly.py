from sklearn.cluster import KMeans
import numpy as np
import matplotlib.pyplot as plt

def kmeans_detector(data, n_clusters=2, threshold=0.95):
    """
    Detect anomalies using K-Means clustering.
    
    Parameters:
    data (array-like): Input data (must be 2D array)
    n_clusters (int): Number of clusters
    threshold (float): Percentile threshold for anomaly scores
    
    Returns:
    array: Boolean mask where True indicates anomalies
    """
    # Ensure data is 2D
    if len(data.shape) == 1:
        data = data.reshape(-1, 1)
    
    # Fit KMeans
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(data)
    
    # Get cluster centers and labels
    centers = kmeans.cluster_centers_
    labels = kmeans.labels_
    
    # Calculate distance to assigned cluster center
    distances = np.zeros(len(data))
    for i in range(len(data)):
        cluster_center = centers[labels[i]]
        distances[i] = np.linalg.norm(data[i] - cluster_center)
    
    # Find anomalies
    threshold_value = np.percentile(distances, threshold * 100)
    anomalies = distances > threshold_value
    
    return anomalies, distances, labels, centers

# Generate 2D sample data with anomalies
np.random.seed(42)
normal_data = np.random.normal(0, 1, (1000, 2))
anomalies = np.random.uniform(-5, 5, (20, 2))
data_2d = np.vstack([normal_data, anomalies])

# Detect anomalies using KMeans
detected, distances, labels, centers = kmeans_detector(data_2d, n_clusters=2, threshold=0.95)

# Plot results
plt.figure(figsize=(10, 10))
plt.scatter(data_2d[:, 0], data_2d[:, 1], c=['blue' if not x else 'red' for x in detected], alpha=0.5)
plt.scatter(centers[:, 0], centers[:, 1], c='black', marker='X', s=200, label='Cluster Centers')
plt.title('KMeans Anomaly Detection')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()
plt.grid(True)
plt.show()

