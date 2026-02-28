import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

def autoencoder_detector(data, encoding_dim=2, epochs=50, batch_size=32, threshold=0.95):
    """
    Detect anomalies using Autoencoder.
    
    Parameters:
    data (array-like): Input data (must be 2D array)
    encoding_dim (int): Dimension of the encoded representation
    epochs (int): Number of training epochs
    batch_size (int): Batch size for training
    threshold (float): Percentile threshold for reconstruction error
    
    Returns:
    array: Boolean mask where True indicates anomalies
    """
    # Ensure data is 2D
    if len(data.shape) == 1:
        data = data.reshape(-1, 1)
    
    # Standardize the data
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)
    
    # Get input dimension
    input_dim = data.shape[1]
    
    # Build autoencoder model
    input_layer = Input(shape=(input_dim,))
    encoder = Dense(encoding_dim, activation='relu')(input_layer)
    decoder = Dense(input_dim, activation='linear')(encoder)
    autoencoder = Model(inputs=input_layer, outputs=decoder)
    
    # Compile and train
    autoencoder.compile(optimizer='adam', loss='mean_squared_error')
    autoencoder.fit(scaled_data, scaled_data, epochs=epochs, batch_size=batch_size, 
                   verbose=0, shuffle=True)
    
    # Get reconstructed data
    reconstructions = autoencoder.predict(scaled_data)
    # Calculate reconstruction error (MSE) for each sample
    mse = np.mean(np.power(scaled_data - reconstructions, 2), axis=1)
    # Find anomalies
    threshold_value = np.percentile(mse, threshold * 100)
    anomalies = mse > threshold_value
    
    return anomalies, mse

# Generate more complex data with anomalies
np.random.seed(42)
normal_data1 = np.random.multivariate_normal([-2, -2], [[1, 0.5], [0.5, 1]], 500)
normal_data2 = np.random.multivariate_normal([2, 2], [[1, -0.5], [-0.5, 1]], 500)
normal_data = np.vstack([normal_data1, normal_data2])
anomalies = np.random.uniform(-6, 6, (20, 2))
complex_data = np.vstack([normal_data, anomalies])

# Detect anomalies using Autoencoder
detected, scores = autoencoder_detector(complex_data, encoding_dim=1, epochs=100, threshold=0.98)

# Plot results
plt.figure(figsize=(10, 10))
sc = plt.scatter(complex_data[:, 0], complex_data[:, 1], c=scores, cmap='viridis', alpha=0.5)
plt.colorbar(sc, label='Reconstruction Error')
plt.scatter(complex_data[detected, 0], complex_data[detected, 1], edgecolors='r', 
            facecolors='none', s=100, label='Anomalies')
plt.title('Autoencoder-Based Anomaly Detection')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()
plt.grid(True)
plt.show()

