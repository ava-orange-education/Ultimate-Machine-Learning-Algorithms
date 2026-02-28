import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
# Load the Iris dataset
iris = load_iris()
X, y = iris.data, iris.target
feature_names = iris.feature_names
target_names = iris.target_names
# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Create and train a decision tree classifier
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
# Make predictions
y_pred = dt.predict(X_test)
# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=target_names))
# Plot confusion matrix
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()
# Visualize the decision tree
plt.figure(figsize=(20, 10))
plot_tree(dt, filled=True, feature_names=feature_names, class_names=target_names, rounded=True)
plt.title('Decision Tree for Iris Dataset')
plt.show()
# Feature importance
importances = dt.feature_importances_
indices = np.argsort(importances)[::-1]
plt.figure(figsize=(10, 6))
plt.title('Feature Importances')
plt.bar(range(X.shape[1]), importances[indices], align='center')
plt.xticks(range(X.shape[1]), [feature_names[i] for i in indices], rotation=90)
plt.tight_layout()
plt.show()
# Grid search for optimal hyperparameters
param_grid = {
    'max_depth': [None, 3, 5, 7, 10],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'criterion': ['gini', 'entropy']
}

grid_search = GridSearchCV(DecisionTreeClassifier(random_state=42), 
                          param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train, y_train)

print("\nBest Hyperparameters:")
print(grid_search.best_params_)

# Create and train a pruned decision tree
best_dt = grid_search.best_estimator_
best_dt.fit(X_train, y_train)

# Make predictions with the pruned tree
y_pred_pruned = best_dt.predict(X_test)

# Evaluate the pruned model
accuracy_pruned = accuracy_score(y_test, y_pred_pruned)
print(f"\nPruned Tree Accuracy: {accuracy_pruned:.4f}")
print("\nPruned Tree Classification Report:")
print(classification_report(y_test, y_pred_pruned, target_names=target_names))

# Visualize the pruned decision tree
plt.figure(figsize=(20, 10))
plot_tree(best_dt, filled=True, feature_names=feature_names, class_names=target_names, rounded=True)
plt.title('Pruned Decision Tree for Iris Dataset')
plt.show()

# Compare unpruned vs pruned tree size
print(f"\nUnpruned Tree Nodes: {dt.tree_.node_count}")
print(f"Pruned Tree Nodes: {best_dt.tree_.node_count}")

