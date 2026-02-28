from sklearn.ensemble import IsolationForest
import numpy as np
import matplotlib.pyplot as plt

def iforest_detector(data, n_estimators=100, contamination=0.05, random_state=42):
    """
    Detect anomalies using Isolation Forest.
    
    Parameters:
    data (array-like): Input data (must be 2D array)
    n_estimators (int): Number of base estimators
    contamination (float): Expected proportion of outliers
    random_state (int): Random seed
    
    Returns:
    array: Boolean mask where True indicates anomalies
    """
    # Ensure data is 2D
    if len(data.shape) == 1:
        data = data.reshape(-1, 1)
    
    # Fit Isolation Forest
    iforest = IsolationForest(n_estimators=n_estimators, contamination=contamination, random_state=random_state)
    iforest.fit(data)
    
    # Get predictions (1 for inliers, -1 for outliers)
    predictions = iforest.predict(data)
    
    # Convert to boolean mask for anomalies
    anomalies = predictions == -1
    
    # Get anomaly scores
    scores = -iforest.decision_function(data)  # Negative so higher = more anomalous
    
    return anomalies, scores

# Generate 2D sample data with anomalies
np.random.seed(42)
normal_data = np.random.normal(0, 1, (1000, 2))
anomalies = np.random.uniform(-5, 5, (20, 2))
data_2d = np.vstack([normal_data, anomalies])

# Detect anomalies using Isolation Forest
detected, scores = iforest_detector(data_2d, contamination=0.02)

# Plot results
plt.figure(figsize=(10, 10))
sc = plt.scatter(data_2d[:, 0], data_2d[:, 1], c=scores, cmap='viridis', alpha=0.5)
plt.colorbar(sc, label='Anomaly Score')
plt.scatter(data_2d[detected, 0], data_2d[detected, 1], edgecolors='r', facecolors='none', s=100, label='Anomalies')
plt.title('Isolation Forest')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()
plt.grid(True)
plt.show()

