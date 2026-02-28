from sklearn.model_selection import RandomizedSearchCV
from sklearn.neural_network import MLPClassifier
from scipy.stats import uniform, randint
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import accuracy_score
# Define the parameter space
param_dist = {
    'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50), (100, 100)],
    'activation': ['relu', 'tanh'],
    'solver': ['adam', 'sgd'],
    'alpha': uniform(0.0001, 0.001),
    'learning_rate_init': uniform(0.001, 0.01),
    'batch_size': randint(32, 128)
}

# Load the digits dataset
digits = load_digits()
X, y = digits.data, digits.target

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create the model
mlp = MLPClassifier(max_iter=100, random_state=42)

# Set up the random search
random_search = RandomizedSearchCV(
    mlp, param_distributions=param_dist,
    n_iter=20, cv=3, scoring='accuracy',
    n_jobs=-1, random_state=42
)

# Perform the search
random_search.fit(X_train_scaled, y_train)

# Print the best parameters
print("Best parameters found:")
print(random_search.best_params_)

# Train the model with the best parameters
best_mlp = random_search.best_estimator_
best_mlp.fit(X_train_scaled, y_train)

# Evaluate the tuned model
y_pred = best_mlp.predict(X_test_scaled)
print(f"\nTuned model accuracy: {accuracy_score(y_test, y_pred):.4f}")

