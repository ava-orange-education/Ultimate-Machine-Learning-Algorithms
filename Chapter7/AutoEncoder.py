import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.datasets import fetch_openml

# Load MNIST for demonstration
mnist = fetch_openml('mnist_784', version=1)
X = mnist.data.astype('float32') / 255.0  # Normalize to [0,1]
y = mnist.target.astype('int')

# Use a subset for demonstration
n_samples = 5000
X_subset = X[:n_samples]
y_subset = y[:n_samples]

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X_subset, y_subset, test_size=0.2, random_state=42)

# Define the autoencoder architecture
input_dim = X_train.shape[1]  # 784 for MNIST
encoding_dim = 32  # Compressed representation size

# This is our input placeholder
input_img = Input(shape=(input_dim,))

# "Encoder" layers
encoded = Dense(128, activation='relu')(input_img)
encoded = Dense(64, activation='relu')(encoded)
encoded = Dense(encoding_dim, activation='relu')(encoded)

# "Decoder" layers
decoded = Dense(64, activation='relu')(encoded)
decoded = Dense(128, activation='relu')(decoded)
decoded = Dense(input_dim, activation='sigmoid')(decoded)

# Create the autoencoder model
autoencoder = Model(input_img, decoded)

# Create the encoder model
encoder = Model(input_img, encoded)

# Compile the autoencoder
autoencoder.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy')

# Train the autoencoder
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
history = autoencoder.fit(
    X_train, X_train,  # Input is the same as target for autoencoders
    epochs=50,
    batch_size=256,
    shuffle=True,
    validation_split=0.2,
    callbacks=[early_stopping],
    verbose=1
)

# Encode and decode test images
encoded_imgs = encoder.predict(X_test)
decoded_imgs = autoencoder.predict(X_test)

# Visualize the learning curve
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Autoencoder Training')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()


# Visualize the original and reconstructed images
n = 10  # Number of digits to display
plt.figure(figsize=(20, 4))

for i in range(n):
    # Original
    ax = plt.subplot(2, n, i + 1)
    plt.imshow(np.asarray(X_test)[i].reshape(28, 28), cmap='gray')
    plt.title("Original")
    plt.axis('off')
    
    # Reconstruction
    ax = plt.subplot(2, n, i + 1 + n)
    plt.imshow(decoded_imgs[i].reshape(28, 28), cmap='gray')
    plt.title("Reconstructed")
    plt.axis('off')

plt.tight_layout()
plt.show()

# Visualize the encoded data in 2D using t-SNE
from sklearn.manifold import TSNE
# Project the encoded data to 2D for visualization
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
encoded_imgs_2d = tsne.fit_transform(encoded_imgs)

plt.figure(figsize=(12, 10))
scatter = plt.scatter(encoded_imgs_2d[:, 0], encoded_imgs_2d[:, 1], c=y_test, cmap='tab10', alpha=0.7, s=30)
plt.colorbar(scatter, label='Digit')
plt.title('t-SNE Visualization of Encoded MNIST Digits')
plt.grid(True, alpha=0.3)
plt.show()
