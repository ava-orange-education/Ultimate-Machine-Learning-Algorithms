from sklearn.datasets import load_iris
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, homogeneity_score, completeness_score, v_measure_score



def comprehensive_cluster_evaluation(X, labels, true_labels=None):
     results = {} 
    # Internal evaluation (doesn't require ground truth)
    results['Silhouette Score'] = silhouette_score(X, labels)
    results['Calinski-Harabasz Index'] = calinski_harabasz_score(X, labels)
    results['Davies-Bouldin Index'] = davies_bouldin_score(X, labels)
    # External evaluation (requires ground truth)
    if true_labels is not None:
        results['Adjusted Rand Index'] = adjusted_rand_score(true_labels, labels)
        results['Homogeneity'] = homogeneity_score(true_labels, labels)
        results['Completeness'] = completeness_score(true_labels, labels)
        results['V-measure'] = v_measure_score(true_labels, labels)
    
    # Print results
    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")
    
    return results
def iris_clustering_case_study():
    """Case study comparing different clustering algorithms on the Iris dataset."""
    # Load and prepare data
    iris = load_iris()
    X = iris.data
    y = iris.target
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    # Apply different clustering algorithms
    algorithms = {
        'K-means (k=3)': KMeans(n_clusters=3, random_state=42),
        'DBSCAN': DBSCAN(eps=0.6, min_samples=5),
        'Agglomerative': AgglomerativeClustering(n_clusters=3)
    }
    # Store results
    results = {}

    # Evaluate each algorithm
    for name, algorithm in algorithms.items():
        labels = algorithm.fit_predict(X_scaled)
        
        # Skip if algorithm couldn't find clusters
        if len(np.unique(labels)) < 2 or -1 in labels and len(np.unique(labels)) < 3:
            print(f"Skipping {name} due to insufficient clusters found")
            continue
        
        # Store cluster labels
        results[name] = labels
        
        # Evaluate clustering
        print(f"\n=== Evaluation for {name} ===")
        eval_results = comprehensive_cluster_evaluation(X_scaled, labels, y)
        
        # Visualize clusters in 2D (using PCA)
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        plt.figure(figsize=(8, 6))
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='viridis', 
                            alpha=0.8, s=50, edgecolors='w')
        
        # Add ground truth boundaries for reference (simplified)
        centers = np.array([X_pca[y == i].mean(axis=0) for i in range(3)])
        plt.scatter(centers[:, 0], centers[:, 1], c='red', marker='x', s=100, 
                    label='True Centers')
        plt.title(f'Cluster Visualization: {name}')
        plt.xlabel('PCA Component 1')
        plt.ylabel('PCA Component 2')
        plt.legend(*scatter.legend_elements(), title="Clusters")
        plt.tight_layout()
        plt.show()
    
    # Compare algorithms
    compare_metrics = ['Silhouette Score', 'Adjusted Rand Index']
    compare_results = []
    
    for name, labels in results.items():
        row = {'Algorithm': name}
        
        # Calculate metrics
        row['Silhouette Score'] = silhouette_score(X_scaled, labels)
        row['Adjusted Rand Index'] = adjusted_rand_score(y, labels)
        
        compare_results.append(row)
    
    # Display comparison table
    comparison_df = pd.DataFrame(compare_results)
    print("\n=== Algorithm Comparison ===")
    print(comparison_df)
    
    # Visualize comparison
    plt.figure(figsize=(10, 6))
    comparison_df_melted = pd.melt(comparison_df, id_vars=['Algorithm'], 
                                   value_vars=compare_metrics,
                                   var_name='Metric', value_name='Score')
    
    sns.barplot(x='Algorithm', y='Score', hue='Metric', data=comparison_df_melted)
    plt.title('Clustering Algorithm Comparison')
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.show()
    
    return results, comparison_df

iris_clustering_case_study()

