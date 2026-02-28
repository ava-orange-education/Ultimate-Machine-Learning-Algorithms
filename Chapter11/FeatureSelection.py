from sklearn.feature_selection import SelectKBest, chi2
import numpy as np

def select_best_features(X_train, y_train, X_test, k=1000):
    """
    Select the k best features based on chi-square test.
    
    Parameters:
    X_train (scipy.sparse.csr_matrix): Training feature matrix
    y_train (numpy.ndarray): Training labels
    X_test (scipy.sparse.csr_matrix): Test feature matrix
    k (int): Number of top features to select
    
    Returns:
    tuple: (reduced training features, reduced test features)
    """
    # Create the selector
    selector = SelectKBest(chi2, k=k)
    
    # Fit and transform the training data
    X_train_reduced = selector.fit_transform(X_train, y_train)
    
    # Transform the test data
    X_test_reduced = selector.transform(X_test)
    
    return X_train_reduced, X_test_reduced, selector

# Example usage
from sklearn.model_selection import train_test_split
# Generate dummy labels for our example emails
y = np.array([1, 0, 1])  # 1 for spam, 0 for ham

# Split into train and test (in a real scenario, you'd have more data)
X_train, X_test, y_train, y_test = train_test_split(
    tfidf_features, y, test_size=0.33, random_state=42
)

# Select best features
X_train_reduced, X_test_reduced, selector = select_best_features(X_train, y_train, X_test, k=2)
print("\nOriginal feature count:", X_train.shape[1])
print("Reduced feature count:", X_train_reduced.shape[1])

# Get the indices of the selected features
selected_indices = selector.get_support(indices=True)
selected_features = [tfidf_feature_names[i] for i in selected_indices]
print("Selected features:", selected_features)

