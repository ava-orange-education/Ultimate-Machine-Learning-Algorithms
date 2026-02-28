import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler
# Generate sample data with known ground truth labels
n_samples = 500
n_clusters = 4
random_state = 42
# Create dataset with overlapping clusters to demonstrate imperfect clustering
X, true_labels = make_blobs(n_samples=n_samples, centers=n_clusters,
                           cluster_std=[0.8, 1.2, 0.6, 1.0],
                           random_state=random_state)
# Scale features
X = StandardScaler().fit_transform(X)
# Apply clustering algorithm with slightly wrong number of clusters
# to create interesting BCubed metrics
wrong_n_clusters = 5  # Intentionally different from true clusters
kmeans = KMeans(n_clusters=wrong_n_clusters, random_state=random_state)
predicted_labels = kmeans.fit_predict(X)
# Visualize true clusters vs predicted clusters
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
# Plot true clusters
colors1 = plt.cm.viridis(np.linspace(0, 1, n_clusters))
for i, color in zip(range(n_clusters), colors1):
    ax1.scatter(X[true_labels == i, 0], X[true_labels == i, 1], 
               color=color, s=30, alpha=0.7, label=f'Cluster {i}')
ax1.set_title('True Clusters')
ax1.legend()

# Plot predicted clusters
colors2 = plt.cm.viridis(np.linspace(0, 1, wrong_n_clusters))
for i, color in zip(range(wrong_n_clusters), colors2):
    ax2.scatter(X[predicted_labels == i, 0], X[predicted_labels == i, 1], 
               color=color, s=30, alpha=0.7, label=f'Cluster {i}')
ax2.set_title('Predicted Clusters')
ax2.legend()
plt.tight_layout()
plt.show()

# Create mappings from labels to items
true_clusters = {}
for i, label in enumerate(true_labels):
    if label not in true_clusters:
        true_clusters[label] = []
    true_clusters[label].append(i)    
pred_clusters = {}
for i, label in enumerate(predicted_labels):
    if label not in pred_clusters:
        pred_clusters[label] = []
    pred_clusters[label].append(i)
# Calculate BCubed Precision
precision_sum = 0
for i, pred_label in enumerate(predicted_labels):
    # Items in the same predicted cluster
    pred_cluster = pred_clusters[pred_label]
    # Items that match in the predicted cluster
    true_label = true_labels[i]
    correct = sum(1 for j in pred_cluster if true_labels[j] == true_label)
     # Precision for this item
    precision_sum += correct / len(pred_cluster)
bcubed_precision = precision_sum / len(predicted_labels)

# Calculate BCubed Recall
recall_sum = 0
for i, true_label in enumerate(true_labels):
    # Items in the same true cluster
    true_cluster = true_clusters[true_label]
     # Items that match in the true cluster
    pred_label = predicted_labels[i]
    correct = sum(1 for j in true_cluster if predicted_labels[j] == pred_label)
     # Recall for this item
    recall_sum += correct / len(true_cluster)

bcubed_recall = recall_sum / len(true_labels)

# Calculate F1 score
if bcubed_precision + bcubed_recall > 0:
    bcubed_f1 = 2 * bcubed_precision * bcubed_recall / (bcubed_precision + bcubed_recall)
else:
    bcubed_f1 = 0

# Print BCubed metrics
print(f"BCubed Precision: {bcubed_precision:.4f}")
print(f"BCubed Recall: {bcubed_recall:.4f}")
print(f"BCubed F1: {bcubed_f1:.4f}")

BCubed Precision: 1.0000
BCubed Recall: 0.8764
BCubed F1: 0.9341

# Analysis of clustering quality
if bcubed_f1 > 0.8:
    print("\nExcellent clustering: Very close to ground truth")
elif bcubed_f1 > 0.6:
    print("\nGood clustering: Most points are correctly grouped")
elif bcubed_f1 > 0.4:
    print("\nFair clustering: Some structure is captured correctly")
else:
    print("\nPoor clustering: Significant differences from ground truth")

# Detailed cluster analysis
print("\nDetailed analysis of clusters:")
for i in range(wrong_n_clusters):
    cluster_indices = np.where(predicted_labels == i)[0]
    cluster_size = len(cluster_indices)
    
    # Count true labels in this predicted cluster
    true_label_counts = {}
    for idx in cluster_indices:
        label = true_labels[idx]
        true_label_counts[label] = true_label_counts.get(label, 0) + 1
    
    # Find dominant true label
    dominant_label = max(true_label_counts.items(), key=lambda x: x[1])
    purity = dominant_label[1] / cluster_size
    
    print(f"Predicted Cluster {i} (size: {cluster_size}):")
    print(f"  Dominant true label: {dominant_label[0]} ({dominant_label[1]} points, {purity:.2%} purity)")
    print(f"  Composition: {true_label_counts}")

