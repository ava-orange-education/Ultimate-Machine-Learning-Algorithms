from sklearn.datasets import make_moons, make_circles
from sklearn.svm import SVC
import matplotlib.pyplot as plt
import numpy as np

# Generate synthetic datasets
X_moons, y_moons = make_moons(n_samples=200, noise=0.15, random_state=42)
X_circles, y_circles = make_circles(n_samples=200, noise=0.15, factor=0.5, random_state=42)

# Define function to plot decision boundaries
def plot_decision_boundary(X, y, model, title, ax):
    # Set min and max values with some padding
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    h = 0.02  # Step size in the mesh
    
    # Generate a grid of points
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    
    # Predict class for each point in the mesh
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Plot the decision boundary and training points
    ax.contourf(xx, yy, Z, cmap=plt.cm.coolwarm, alpha=0.8)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.coolwarm, edgecolors='k')
    ax.set_title(title)
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')

# List of kernels to try
kernels = ['linear', 'poly', 'rbf', 'sigmoid']

# Plot decision boundaries for the moons dataset
fig, axes = plt.subplots(2, 4, figsize=(20, 10))

for i, kernel in enumerate(kernels):
    # Train SVM with the current kernel
    svm = SVC(kernel=kernel, gamma='scale')
    svm.fit(X_moons, y_moons)
    
    # Plot decision boundary
    plot_decision_boundary(X_moons, y_moons, svm, f'Moons - {kernel.capitalize()} Kernel', axes[0, i])
    
    # Train SVM with the current kernel for circles dataset
    svm = SVC(kernel=kernel, gamma='scale')
    svm.fit(X_circles, y_circles)
    
    # Plot decision boundary
    plot_decision_boundary(X_circles, y_circles, svm, f'Circles - {kernel.capitalize()} Kernel', axes[1, i])

plt.tight_layout()
plt.show()

