from sklearn.neighbors import LocalOutlierFactor
import numpy as np
import matplotlib.pyplot as plt

def lof_detector(data, n_neighbors=20, contamination=0.05):
    """
    Detect anomalies using Local Outlier Factor.
    
    Parameters:
    data (array-like): Input data (must be 2D array)
    n_neighbors (int): Number of neighbors
    contamination (float): Expected proportion of outliers
    
    Returns:
    array: Boolean mask where True indicates anomalies
    """
    # Ensure data is 2D
    if len(data.shape) == 1:
        data = data.reshape(-1, 1)
    
    # Fit LOF
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
    predictions = lof.fit_predict(data)
    
    # LOF assigns -1 to outliers and 1 to inliers
    anomalies = predictions == -1
    
    # Get LOF scores (negative of _decision_function)
    # Higher score = more anomalous
    if hasattr(lof, '_decision_function'):
        scores = -lof._decision_function(data)
    else:
        scores = -lof.decision_function(data)  # In newer sklearn versions
    
    return anomalies, scores

# Generate 2D sample data with anomalies
np.random.seed(42)
normal_data = np.random.normal(0, 1, (1000, 2))
anomalies = np.random.uniform(-5, 5, (20, 2))
data_2d = np.vstack([normal_data, anomalies])


# Detect anomalies using LOF
detected, scores = lof_detector(data_2d, n_neighbors=20, contamination=0.02)

# Plot results
plt.figure(figsize=(10, 10))
sc = plt.scatter(data_2d[:, 0], data_2d[:, 1], c=scores, cmap='viridis', alpha=0.5)
plt.colorbar(sc, label='LOF Score')
plt.scatter(data_2d[detected, 0], data_2d[detected, 1], edgecolors='r', facecolors='none', s=100, label='Anomalies')
plt.title('Local Outlier Factor (LOF)')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()
plt.grid(True)
plt.show()

