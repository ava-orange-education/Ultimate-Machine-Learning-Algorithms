from sklearn.datasets import load_iris
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Load the Iris dataset
iris = load_iris()
X, y = iris.data, iris.target

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# One-vs-Rest strategy
ovr_svm = SVC(decision_function_shape='ovr', kernel='rbf', gamma='scale')
ovr_svm.fit(X_train, y_train)
y_pred_ovr = ovr_svm.predict(X_test)

# One-vs-One strategy
ovo_svm = SVC(decision_function_shape='ovo', kernel='rbf', gamma='scale')
ovo_svm.fit(X_train, y_train)
y_pred_ovo = ovo_svm.predict(X_test)

# Evaluate the models
print("One-vs-Rest SVM:")
print(f"Accuracy: {accuracy_score(y_test, y_pred_ovr):.4f}")
print(classification_report(y_test, y_pred_ovr, target_names=iris.target_names))

print("\nOne-vs-One SVM:")
print(f"Accuracy: {accuracy_score(y_test, y_pred_ovo):.4f}")
print(classification_report(y_test, y_pred_ovo, target_names=iris.target_names))

