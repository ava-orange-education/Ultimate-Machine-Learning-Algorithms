import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import resample
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

class RandomForest:
    def __init__(self, n_estimators=100, max_features='auto', random_state=None):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.random_state = random_state
        self.trees = []
        
    def fit(self, X, y):
        n_samples, n_features = X.shape
        
        # Determine max_features
        if self.max_features == 'auto':
            max_features = int(np.sqrt(n_features))
        elif self.max_features == 'sqrt':
            max_features = int(np.sqrt(n_features))
        elif self.max_features == 'log2':
            max_features = int(np.log2(n_features))
        elif isinstance(self.max_features, int):
            max_features = min(self.max_features, n_features)
        else:  # Default to sqrt
            max_features = int(np.sqrt(n_features))
        
        # Initialize random state
        rng = np.random.RandomState(self.random_state)
        
        # Train trees in parallel
        for i in range(self.n_estimators):
            # Create bootstrap sample
            indices = resample(range(n_samples), replace=True, n_samples=n_samples,   random_state=rng)
            X_bootstrap = X[indices]
            y_bootstrap = y[indices]
            
            # Create and train a decision tree
            tree = DecisionTreeClassifier(max_features=max_features, random_state=rng)
            tree.fit(X_bootstrap, y_bootstrap)
            self.trees.append(tree)
        
        return self
    
    def predict(self, X):
        # Get predictions from all trees
        predictions = np.array([tree.predict(X) for tree in self.trees])
        
        # Take majority vote for classification
        majority_vote = np.apply_along_axis(
            lambda x: np.bincount(x).argmax(),
            axis=0,
            arr=predictions
        )
        
        return majority_vote

# Generate a synthetic dataset
X, y = make_classification(n_samples=1000, n_features=20, n_informative=15,
                          n_redundant=5, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a Random Forest model
rf = RandomForest(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Make predictions
y_pred = rf.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")

