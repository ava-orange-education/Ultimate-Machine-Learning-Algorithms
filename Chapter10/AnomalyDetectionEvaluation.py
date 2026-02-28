import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

def evaluate_anomaly_detector(y_true, y_pred, y_scores=None):
    """
    Evaluate anomaly detection model.
    
    Parameters:
    y_true (array-like): Ground truth labels (1 for anomalies)
    y_pred (array-like): Predicted labels (1 for anomalies)
    y_scores (array-like, optional): Anomaly scores for ROC-AUC calculation
    Returns:
    dict: Evaluation metrics
    """
    # Calculate precision, recall, and F1-score
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='binary', pos_label=1
    )
    metrics = {
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }
    # Calculate ROC-AUC if scores are provided
    if y_scores is not None:
        auc = roc_auc_score(y_true, y_scores)
        metrics['roc_auc'] = auc
    
    return metrics

# Create synthetic dataset with known anomalies
np.random.seed(42)
n_samples = 1000
n_outliers = 50

# Generate normal samples and outliers
X = 0.3 * np.random.randn(n_samples - n_outliers, 2)
X = np.r_[X, np.random.uniform(low=-4, high=4, size=(n_outliers, 2))]

# True labels (1 for outliers)
y_true = np.zeros(n_samples, dtype=int)
y_true[-n_outliers:] = 1

# Isolation Forest
clf_if = IsolationForest(contamination=n_outliers/n_samples, random_state=42)
clf_if.fit(X)
y_pred_if = (clf_if.predict(X) == -1).astype(int)
scores_if = -clf_if.decision_function(X)

# Local Outlier Factor
clf_lof = LocalOutlierFactor(n_neighbors=20, contamination=n_outliers/n_samples)
y_pred_lof = (clf_lof.fit_predict(X) == -1).astype(int)
scores_lof = -clf_lof.negative_outlier_factor_

# One-Class SVM
clf_ocsvm = OneClassSVM(nu=n_outliers/n_samples, kernel="rbf", gamma=0.1)
clf_ocsvm.fit(X[:-n_outliers])  # Train only on normal data
y_pred_ocsvm = (clf_ocsvm.predict(X) == -1).astype(int)
scores_ocsvm = -clf_ocsvm.decision_function(X)
# Evaluate and compare
results = {
    'Isolation Forest': evaluate_anomaly_detector(y_true, y_pred_if, scores_if),
    'Local Outlier Factor': evaluate_anomaly_detector(y_true, y_pred_lof, scores_lof),
    'One-Class SVM': evaluate_anomaly_detector(y_true, y_pred_ocsvm, scores_ocsvm)
}
# Display results
results_df = pd.DataFrame(results).T
print("Anomaly Detection Model Evaluation:")
print(results_df)
print()
# Plot ROC curves
plt.figure(figsize=(10, 6))
for method, scores in [('Isolation Forest', scores_if), 
                       ('Local Outlier Factor', scores_lof),
                       ('One-Class SVM', scores_ocsvm)]:
    fpr, tpr, _ = roc_curve(y_true, scores)
    auc = roc_auc_score(y_true, scores)
    plt.plot(fpr, tpr, label=f'{method} (AUC = {auc:.3f})', linewidth=2)
plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves for Anomaly Detectors')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Plot PR curves
plt.figure(figsize=(10, 6))
for method, scores in [('Isolation Forest', scores_if), 
                       ('Local Outlier Factor', scores_lof),
                       ('One-Class SVM', scores_ocsvm)]:
    precision, recall, _ = precision_recall_curve(y_true, scores)
    ap = average_precision_score(y_true, scores)
    plt.plot(recall, precision, label=f'{method} (AP = {ap:.3f})', linewidth=2)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curves for Anomaly Detectors')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


def threshold_optimization(y_true, y_scores, metric='f1', thresholds=None):
    """
    Find optimal threshold for converting anomaly scores to binary decisions.
    
    Parameters:
    y_true (array-like): Ground truth labels (1 for anomalies)
    y_scores (array-like): Anomaly scores
    metric (str): Metric to optimize ('precision', 'recall', 'f1')
    thresholds (array-like, optional): Thresholds to evaluate, if None uses percentiles
    
    Returns:
    float: Optimal threshold
    dict: Performance at different thresholds
    """
    from sklearn.metrics import precision_recall_fscore_support
    
    # Generate thresholds if not provided
    if thresholds is None:
        percentiles = np.linspace(80, 99, 20)
        thresholds = [np.percentile(y_scores, p) for p in percentiles]
    
    # Evaluate each threshold
    results = []
    for threshold in thresholds:
        y_pred = (y_scores >= threshold).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='binary', pos_label=1, zero_division=0
        )
        
        results.append({
            'threshold': threshold,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        })
    
    # Convert to DataFrame
    results_df = pd.DataFrame(results)
    
    # Find optimal threshold based on specified metric
    if metric == 'precision':
        best_idx = results_df['precision'].argmax()
    elif metric == 'recall':
        best_idx = results_df['recall'].argmax()
    else:  # Default to F1
        best_idx = results_df['f1_score'].argmax()
    
    optimal_threshold = results_df.iloc[best_idx]['threshold']
    
    # Plot results
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 1, 1)
    plt.plot(results_df['threshold'], results_df['precision'], 'b-', label='Precision')
    plt.plot(results_df['threshold'], results_df['recall'], 'g-', label='Recall')
    plt.plot(results_df['threshold'], results_df['f1_score'], 'r-', label='F1-Score')
    plt.axvline(x=optimal_threshold, color='k', linestyle='--', label=f'Optimal Threshold: {optimal_threshold:.3f}')
    plt.xlabel('Threshold')
    plt.ylabel('Score')
    plt.title('Metrics vs Threshold')
    plt.legend()
    plt.grid(True)
    
    # Plot precision-recall tradeoff
    plt.subplot(2, 1, 2)
    plt.plot(results_df['recall'], results_df['precision'], 'b-o')
    best_point = (results_df.iloc[best_idx]['recall'], results_df.iloc[best_idx]['precision'])
    plt.plot(best_point[0], best_point[1], 'ro', markersize=10, label=f'Optimal (F1={results_df.iloc[best_idx]["f1_score"]:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Tradeoff')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
    return optimal_threshold, results_df

# Optimize threshold for Isolation Forest
optimal_threshold, threshold_results = threshold_optimization(y_true, scores_if)

# Use optimal threshold
y_pred_optimal = (scores_if >= optimal_threshold).astype(int)
metrics_optimal = evaluate_anomaly_detector(y_true, y_pred_optimal)
print(f"Metrics with optimal threshold: {metrics_optimal}")
