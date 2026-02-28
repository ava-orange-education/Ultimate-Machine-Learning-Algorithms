from sklearn.model_selection import GridSearchCV
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier 
from sklearn.model_selection import train_test_split 
from sklearn.metrics import accuracy_score
# Define parameter grid
param_grid = {
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.01, 0.1, 0.2],
    'max_depth': [3, 5, 7],
    'subsample': [0.8, 1.0],
    'min_samples_split': [2, 5, 10]
}

# Create a Gradient Boosting classifier
gb = GradientBoostingClassifier(random_state=42)

# For classification
X_cls, y_cls = make_classification(n_samples=1000, n_features=10, random_state=42)
X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(X_cls, y_cls, test_size=0.2, random_state=42)

# Perform grid search
grid_search = GridSearchCV(gb, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train_cls, y_train_cls)

# Print best parameters
print("Best parameters:", grid_search.best_params_)

# Evaluate the tuned model
best_gb = grid_search.best_estimator_
y_pred = best_gb.predict(X_test_cls)
accuracy = accuracy_score(y_test_cls, y_pred)
print(f"Tuned model accuracy: {accuracy:.4f}")

