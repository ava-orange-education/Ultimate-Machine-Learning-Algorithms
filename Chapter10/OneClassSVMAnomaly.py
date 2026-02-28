from sklearn.svm import OneClassSVM
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

def ocsvm_detector(data, nu=0.05, kernel='rbf', gamma='scale'):
    """
    Detect anomalies using One-Class SVM.
    
    Parameters:
    data (array-like): Input data (must be 2D array)
    nu (float): An upper bound on the fraction of training errors
    kernel (str): Kernel type
    gamma (float or str): Kernel coefficient
    
    Returns:
    array: Boolean mask where True indicates anomalies
    """
    # Ensure data is 2D
    if len(data.shape) == 1:
        data = data.reshape(-1, 1)
    
    # Fit One-Class SVM
    ocsvm = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma)
    ocsvm.fit(data)
    
    # Get predictions (1 for inliers, -1 for outliers)
    predictions = ocsvm.predict(data)
    
    # Convert to boolean mask for anomalies
    anomalies = predictions == -1
    
    # Get decision function scores
    scores = -ocsvm.decision_function(data).ravel()  # Negative so higher = more anomalous
    
    return anomalies, scores


# Generate 2D sample data with anomalies
np.random.seed(42)
normal_data = np.random.normal(0, 1, (1000, 2))
anomalies = np.random.uniform(-5, 5, (20, 2))
data_2d = np.vstack([normal_data, anomalies])

# Detect anomalies using One-Class SVM
detected, scores = ocsvm_detector(data_2d, nu=0.02)

# Plot results
plt.figure(figsize=(10, 10))
sc = plt.scatter(data_2d[:, 0], data_2d[:, 1], c=scores, cmap='viridis', alpha=0.5)
plt.colorbar(sc, label='Anomaly Score')
plt.scatter(data_2d[detected, 0], data_2d[detected, 1], edgecolors='r', facecolors='none', s=100, label='Anomalies')
plt.title('One-Class SVM')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()
plt.grid(True)
plt.show()

