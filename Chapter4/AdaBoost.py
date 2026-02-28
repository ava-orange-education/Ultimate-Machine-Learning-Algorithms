import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

class AdaBoost:
    def __init__(self, n_estimators=50, learning_rate=1.0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.estimators = []
        self.estimator_weights = []
        
    def fit(self, X, y):
        n_samples = X.shape[0]
        # Convert y to {-1, 1} for easier calculation
        y_ = np.copy(y)
        y_[y_ == 0] = -1
        
        # Initialize weights
        sample_weights = np.ones(n_samples) / n_samples
        
        for i in range(self.n_estimators):
            # Train a weak learner (decision stump)
            estimator = DecisionTreeClassifier(max_depth=1)
            estimator.fit(X, y_, sample_weight=sample_weights)
            
            # Make predictions
            y_pred = estimator.predict(X)
            # Convert to {-1, 1} if necessary
            if 0 in y_pred:
                y_pred[y_pred == 0] = -1
                
            # Calculate weighted error
            incorrect = y_ != y_pred
            error = np.sum(sample_weights * incorrect) / np.sum(sample_weights)
            
            # Early stopping if error is 0 or >= 0.5
            if error <= 0:
                break
            if error >= 0.5:
                continue
                
            # Calculate estimator weight
            estimator_weight = self.learning_rate * np.log((1 - error) / error) / 2
            
            # Update sample weights
            sample_weights *= np.exp(estimator_weight * incorrect)
            # Normalize weights
            sample_weights /= np.sum(sample_weights)
            
            # Save the estimator and its weight
            self.estimators.append(estimator)
            self.estimator_weights.append(estimator_weight)
            
        return self
    
    def predict(self, X):
        # Predict with each estimator
        n_samples = X.shape[0]
        y_pred = np.zeros(n_samples)
        
        for estimator, weight in zip(self.estimators, self.estimator_weights):
            y_pred += weight * estimator.predict(X)
            
        # Convert back to binary predictions
        return np.sign(y_pred).astype(int)

# Generate a synthetic dataset
X, y = make_classification(n_samples=1000, n_features=10, n_informative=5,
                         n_redundant=5, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train an AdaBoost model
adaboost = AdaBoost(n_estimators=50, learning_rate=1.0)
adaboost.fit(X_train, y_train)

# Make predictions
y_pred = adaboost.predict(X_test)
y_pred[y_pred == -1] = 0  # Convert -1 back to 0 for accuracy calculation

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")

