# Polynomial Regression 
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
# Generate synthetic non-linear data
np.random.seed(42)
X = 6 * np.random.rand(100, 1) - 3
y = 0.5 * X**2 + X + 2 + np.random.randn(100, 1)
# Create a pipeline with polynomial features and linear regression
degrees = [1, 2, 3, 15]
plt.figure(figsize=(14, 8))
for i, degree in enumerate(degrees):
    ax = plt.subplot(2, 2, i + 1)
    # Create and train the model
    model = Pipeline([
        ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
        ('linear', LinearRegression())
    ])
    model.fit(X, y)
    # Plot the results
    X_test = np.linspace(-3, 3, 100).reshape(-1, 1)
    y_pred = model.predict(X_test)
    plt.scatter(X, y, s=20, alpha=0.5)
    plt.plot(X_test, y_pred, color='red', linewidth=2)
    plt.title(f'Polynomial Degree {degree}')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.ylim(-2, 15)
plt.tight_layout()
plt.show()

