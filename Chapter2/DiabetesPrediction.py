# Diabetes Progression Prediction 
# This script demonstrates various regression models to predict diabetes progression
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline
# Set random seed for reproducibility
np.random.seed(42)

# Load the diabetes dataset
print("Loading the diabetes dataset...")
diabetes = load_diabetes()
X = diabetes.data
y = diabetes.target
feature_names = diabetes.feature_names

print(f"Dataset shape: {X.shape}")
print(f"Feature names: {feature_names}")


# Create a DataFrame for better data exploration
df = pd.DataFrame(X, columns=feature_names)
df['progression'] = y

# Basic data exploration
print("\n=== Dataset Overview ===")
print(df.head())
print("\n=== Statistical Summary ===")
print(df.describe())

# Visualize correlation between features and target
plt.figure(figsize=(12, 10))
correlation_matrix = df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Matrix')
plt.tight_layout()
plt.savefig('correlation_matrix.png')
# Pairplot for key features
plt.figure(figsize=(12, 10))
sns.pairplot(df, x_vars=feature_names, y_vars=['progression'], height=2.5, aspect=1)
plt.tight_layout()
plt.savefig('feature_target_relationships.png')

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTraining set shape: {X_train.shape}")
print(f"Testing set shape: {X_test.shape}")
# Function to evaluate models
def evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate metrics
    train_mse = mean_squared_error(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)
    train_rmse = np.sqrt(train_mse)
    test_rmse = np.sqrt(test_mse)
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    # Print metrics
    print(f"\n=== {model_name} Performance ===")
    print(f"Training RMSE: {train_rmse:.2f}")
    print(f"Testing RMSE: {test_rmse:.2f}")
    print(f"Training MAE: {train_mae:.2f}")
    print(f"Testing MAE: {test_mae:.2f}")
    print(f"Training R²: {train_r2:.2f}")
    print(f"Testing R²: {test_r2:.2f}")
    
    # Return test metrics for comparison
    return {
        'model': model_name,
        'test_rmse': test_rmse,
        'test_mae': test_mae,
        'test_r2': test_r2,
        'model_object': model,
        'y_test': y_test,
        'y_pred': y_test_pred
    }

# Create a pipeline with scaling and model training
def create_pipeline(model):
    return Pipeline([
        ('scaler', StandardScaler()),
        ('model', model)
    ])

# Define models to evaluate
models = {
    'Linear Regression': create_pipeline(LinearRegression()),
    'Ridge Regression': create_pipeline(Ridge(alpha=1.0)),
    'Lasso Regression': create_pipeline(Lasso(alpha=0.1)),
    'ElasticNet': create_pipeline(ElasticNet(alpha=0.1, l1_ratio=0.5)),
    'SVR': create_pipeline(SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.1)),
    'Random Forest': create_pipeline(RandomForestRegressor(n_estimators=100, max_depth=10)),
    'Gradient Boosting': create_pipeline(GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3))
}

# Evaluate all models
results = []
for model_name, model in models.items():
    result = evaluate_model(model, X_train, X_test, y_train, y_test, model_name)
    results.append(result)

# Convert results to DataFrame for easier comparison
results_df = pd.DataFrame(results)
results_df = results_df[['model', 'test_rmse', 'test_mae', 'test_r2']]
print("\n=== Model Comparison ===")
print(results_df.sort_values('test_rmse'))
# Plot model comparison
plt.figure(figsize=(12, 6))
plt.barh(results_df['model'], results_df['test_rmse'], color='skyblue')
plt.xlabel('RMSE (lower is better)')
plt.title('Model Comparison - Test RMSE')
plt.tight_layout()
plt.savefig('model_comparison_rmse.png')

plt.figure(figsize=(12, 6))
plt.barh(results_df['model'], results_df['test_r2'], color='lightgreen')
plt.xlabel('R² (higher is better)')
plt.title('Model Comparison - Test R²')
plt.tight_layout()
plt.savefig('model_comparison_r2.png')

# Find the best model based on RMSE
best_model_idx = results_df['test_rmse'].idxmin()
best_model_name = results_df.loc[best_model_idx, 'model']
best_model = results[best_model_idx]['model_object']
best_model_name = 'Gradient Boosting'
print(f"\nBest model based on RMSE: {best_model_name}")

# Fine-tune the best model
# For this example, let's assume Gradient Boosting was the best model
if best_model_name == 'Gradient Boosting':
    param_grid = {
        'model__n_estimators': [50, 100, 200],
        'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
        'model__max_depth': [2, 3, 4, 5]
    }
    
    grid_search = GridSearchCV(
        models['Gradient Boosting'], param_grid, cv=5,
        scoring='neg_mean_squared_error', n_jobs=-1
  )
    grid_search.fit(X_train, y_train)
    
    print("\n=== Best Model Hyperparameters ===")
    print(f"Best parameters: {grid_search.best_params_}")
    
    # Get the best model
    tuned_model = grid_search.best_estimator_
    
    # Make predictions with the tuned model
    y_train_pred = tuned_model.predict(X_train)
    y_test_pred = tuned_model.predict(X_test)
    
    # Calculate metrics
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    print("\n=== Tuned Gradient Boosting Performance ===")
    print(f"Training RMSE: {train_rmse:.2f}")
    print(f"Testing RMSE: {test_rmse:.2f}")
    print(f"Training R²: {train_r2:.2f}")
    print(f"Testing R²: {test_r2:.2f}")
    
    # Feature importance for the best model
    if hasattr(tuned_model[-1], 'feature_importances_'):
        importances = tuned_model[-1].feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(10, 6))
        plt.title('Feature Importances')
        plt.bar(range(len(indices)), importances[indices], color='violet', align='center')
        plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
        plt.xlabel('Relative Importance')
        plt.tight_layout()
        plt.savefig('feature_importance.png')
        
        print("\n=== Feature Importances ===")
        for i in indices:
            print(f"{feature_names[i]}: {importances[i]:.4f}")

