from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
# Load the Iris dataset
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
# Standardize the data
scaler = StandardScaler()
X_std = scaler.fit_transform(X)
# Determine number of components based on explained variance
pca = PCA()
pca.fit(X_std)
# Plot the cumulative explained variance
plt.figure(figsize=(10, 6))
cumsum = np.cumsum(pca.explained_variance_ratio_)
plt.step(range(1, len(cumsum)+1), cumsum, where='mid', label='Cumulative explained variance')
# Plot explained variance ratios
plt.bar(range(1, len(pca.explained_variance_ratio_)+1), pca.explained_variance_ratio_, alpha=0.5, 
        label='Individual explained variance')
# Add threshold lines
for threshold in [0.8, 0.9, 0.95]:
    n_components = np.argmax(cumsum >= threshold) + 1
    plt.axhline(y=threshold, linestyle='--', color='r', alpha=0.5)
    plt.axvline(x=n_components, linestyle='--', color='r', alpha=0.5)
    plt.text(n_components+0.5, threshold+0.02, f'{n_components} components for {threshold:.0%}', 
             color='r', alpha=0.5)
plt.xlabel('Number of Components')
plt.ylabel('Explained Variance Ratio')
plt.title('Explained Variance by Components')
plt.legend(loc='best')
plt.grid(True, alpha=0.3)
plt.show()
# Create a plot
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(pca.explained_variance_)+1), pca.explained_variance_, 'o-', markersize=8)
plt.xlabel('Number of Components')
plt.ylabel('Eigenvalue (Variance)')
plt.title('Scree Plot')
plt.grid(True, alpha=0.3)

# Add a vertical line at the elbow point
from sklearn.cluster import KMeans

# Use k-means to find the "elbow" point
x = np.array(range(1, len(pca.explained_variance_)+1)).reshape(-1, 1)
y = pca.explained_variance_.reshape(-1, 1)
data = np.hstack((x, y))

wcss = [] # Within cluster sum of square distance
for i in range(1, min(6, len(pca.explained_variance_))):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(data)
    wcss.append(kmeans.inertia_)

# Calculate the differences
diffs = np.diff(wcss)
elbow = np.argmax(diffs) + 2  # +2 because we start from 1 and due to diff operation

plt.axvline(x=elbow, linestyle='--', color='r', alpha=0.5)
plt.text(elbow+0.5, pca.explained_variance_[elbow-1], f'Elbow at {elbow} components', 
         color='r', alpha=0.7)

plt.show()

