
from sklearn.linear_model import QuantileRegressor
from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt

# Generate synthetic data
np.random.seed(42)
X = 2 * np.random.rand(100, 1)
y = 4 + 3 * X + np.random.randn(100, 1)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train quantile regressors for different quantiles
quantiles = [0.1, 0.5, 0.9]
models = []
for q in quantiles:
    model = QuantileRegressor(quantile=q, solver='highs')
    model.fit(X_train, y_train)
    models.append(model)

# Plot the results
X_test_sorted = np.sort(X_test, axis=0)
plt.figure(figsize=(10, 6))
plt.scatter(X, y, s=20, alpha=0.5)
for i, (q, model) in enumerate(zip(quantiles, models)):
    y_pred = model.predict(X_test_sorted)
    plt.plot(X_test_sorted, y_pred, label=f"Quantile {q}", linestyle=['-', '--', '-.'][i])
plt.legend()
plt.xlabel('X')
plt.ylabel('y')
plt.title('Quantile Regression')
plt.grid(True)
plt.show()

