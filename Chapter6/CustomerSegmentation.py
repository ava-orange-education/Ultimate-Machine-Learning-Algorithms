import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage

# Generate synthetic customer data
np.random.seed(42)
n_samples = 1000

# RFM (Recency, Frequency, Monetary) data
recency = np.random.exponential(scale=30, size=n_samples)  # Days since last purchase
frequency = np.random.poisson(lam=5, size=n_samples)  # Number of purchases
monetary = np.random.gamma(shape=2, scale=50, size=n_samples)  # Average purchase value

# Additional customer attributes
age = np.random.normal(loc=35, scale=10, size=n_samples)
tenure = np.random.gamma(shape=2, scale=10, size=n_samples)  # Years as customer
# Create a customer dataset
customer_data = pd.DataFrame({
    'Recency': recency,
    'Frequency': frequency,
    'Monetary': monetary,
    'Age': age,
    'Tenure': tenure
})
# Add some correlations and segments
# Segment 1: High-value loyal customers (low recency, high frequency, high monetary)
segment1_idx = np.random.choice(n_samples, size=int(n_samples*0.2), replace=False)
customer_data.loc[segment1_idx, 'Recency'] *= 0.5
customer_data.loc[segment1_idx, 'Frequency'] *= 2
customer_data.loc[segment1_idx, 'Monetary'] *= 1.5
customer_data.loc[segment1_idx, 'Tenure'] *= 1.3
# Segment 2: New high-potential customers (high recency, low frequency, high monetary)
segment2_idx = np.random.choice(np.setdiff1d(np.arange(n_samples), segment1_idx), 
                                size=int(n_samples*0.3), replace=False)
customer_data.loc[segment2_idx, 'Recency'] *= 0.8
customer_data.loc[segment2_idx, 'Monetary'] *= 1.2
customer_data.loc[segment2_idx, 'Age'] *= 0.9
customer_data.loc[segment2_idx, 'Tenure'] *= 0.4
# Plot distributions
plt.figure(figsize=(15, 10))


for i, column in enumerate(customer_data.columns):
    plt.subplot(2, 3, i+1)
    sns.histplot(customer_data[column], kde=True)
    plt.title(f'Distribution of {column}')
plt.tight_layout()
plt.show()
# Plot correlation matrix
plt.figure(figsize=(10, 8))
sns.heatmap(customer_data.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Matrix of Customer Features')
plt.show()



# Preprocess data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(customer_data)

# Apply PCA for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print(f"Explained variance ratio: {pca.explained_variance_ratio_}")
print(f"Total explained variance: {sum(pca.explained_variance_ratio_):.2f}")
Explained variance ratio: [0.24979281 0.22062141]
Total explained variance: 0.47
# Find optimal number of clusters using the elbow method
wcss = []
k_range = range(1, 11)
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(10, 6))
plt.plot(k_range, wcss, 'o-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('WCSS')
plt.title('Elbow Method For Optimal k')
plt.grid(True, alpha=0.3)
plt.show()


#Apply K-Means with the optimal number of clusters (let's say k=4 based on analysis)
k = 4
kmeans = KMeans(n_clusters=k, random_state=42)
kmeans_labels = kmeans.fit_predict(X_scaled)

# Add cluster labels to the original data
customer_data['Cluster'] = kmeans_labels

# Apply Hierarchical Clustering
hierarchical = AgglomerativeClustering(n_clusters=k, linkage='ward')
hierarchical_labels = hierarchical.fit_predict(X_scaled)

# Apply DBSCAN
dbscan = DBSCAN(eps=1.0, min_samples=10)
dbscan_labels = dbscan.fit_predict(X_scaled)

# Compare clustering results using PCA visualization
plt.figure(figsize=(18, 6))

# K-Means
plt.subplot(1, 3, 1)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=kmeans_labels, cmap='viridis', 
            marker='o', s=25, edgecolor='k', linewidth=0.5)
centers_pca = pca.transform(scaler.inverse_transform(kmeans.cluster_centers_))
plt.scatter(centers_pca[:, 0], centers_pca[:, 1], 
           marker='X', s=200, c='red', edgecolor='k')
plt.title('K-Means Clustering')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')

# Hierarchical
plt.subplot(1, 3, 2)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=hierarchical_labels, cmap='viridis', 
            marker='o', s=25, edgecolor='k', linewidth=0.5)
plt.title('Hierarchical Clustering')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')

# DBSCAN
plt.subplot(1, 3, 3)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=dbscan_labels, cmap='viridis', 
            marker='o', s=25, edgecolor='k', linewidth=0.5)
plt.title('DBSCAN Clustering')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.tight_layout()
plt.show()



# Radar chart for cluster profiles
def radar_chart(df, cluster_col):
    # Number of variables
    categories = list(df.columns)
    categories.remove(cluster_col)
    N = len(categories)
    
    # Cluster values
    clusters = df[cluster_col].unique()
    cluster_means = df.groupby(cluster_col).mean()
    
    # Scale values between 0 and 1 for radar chart
    scaled_means = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min())
    
    # Set up the radar chart
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Close the loop
    
    fig, ax = plt.subplots(figsize=(12, 8), subplot_kw=dict(polar=True))
    
    # Draw one axis per variable + add labels
    plt.xticks(angles[:-1], categories, size=12)
    
    # Draw ylabels
    ax.set_rlabel_position(0)
    plt.yticks([0.25, 0.5, 0.75], ["0.25", "0.5", "0.75"], color="grey", size=10)
    plt.ylim(0, 1)
    
    # Plot each cluster
    for i, cluster in enumerate(clusters):
        values = scaled_means.loc[cluster].values.tolist()
        values += values[:1]  # Close the loop
        ax.plot(angles, values, linewidth=2, linestyle='solid', label=f'Cluster {cluster}')
        ax.fill(angles, values, alpha=0.1)
    
    # Add legend
    plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))
    plt.title('Cluster Profiles', size=15)
    
    return fig, ax

# Create radar chart
radar_chart(customer_data, 'Cluster')
plt.show()


# Create customer segments based on cluster analysis
print("\nCustomer Segments:")
for cluster in range(k):
    print(f"\nCluster {cluster}:")
    cluster_data = customer_data
# Create customer segments based on cluster analysis
print("\nCustomer Segments:")
for cluster in range(k):
    print(f"\nCluster {cluster}:")
    cluster_data = customer_data[customer_data['Cluster'] == cluster]
    
    # Calculate percentile ranks for each feature in this cluster
    percentiles = {}
    for feature in customer_data.columns[:-1]:  # Exclude cluster column
        avg_value = cluster_data[feature].mean()
        percentile = round(stats.percentileofscore(customer_data[feature], avg_value))
        percentiles[feature] = percentile
    
    # Print cluster size
    cluster_size = len(cluster_data)
    cluster_percentage = cluster_size / len(customer_data) * 100
    print(f"Size: {cluster_size} customers ({cluster_percentage:.1f}% of total)")
    
    # Print feature values
    print("Average Values:")
    for feature in customer_data.columns[:-1]:
        print(f"  {feature}: {cluster_data[feature].mean():.2f} (Percentile: {percentiles[feature]})")
    
    # Assign a meaningful segment name based on characteristics
    if percentiles['Recency'] < 25 and percentiles['Frequency'] > 75 and percentiles['Monetary'] > 75:
        segment_name = "High-Value Loyal Customers"
        marketing_strategy = "Retention and loyalty rewards; exclusive offers; referral programs"
    elif percentiles['Recency'] < 50 and percentiles['Frequency'] < 50 and percentiles['Monetary'] > 50:
        segment_name = "High-Potential New Customers"
        marketing_strategy = "Engagement campaigns; personalized recommendations; incentives for repeat purchases"
    elif percentiles['Recency'] > 75 and percentiles['Frequency'] < 25:
        segment_name = "At-Risk/Churned Customers"
        marketing_strategy = "Reactivation campaigns; special comeback offers; feedback surveys"
    elif percentiles['Frequency'] > 50 and percentiles['Monetary'] < 50:
        segment_name = "Regular Low-Value Customers"
        marketing_strategy = "Cross-selling; upselling to higher-value products; bundle offers"
    else:
        segment_name = "Average Customers"
        marketing_strategy = "General engagement; seasonal promotions; targeted category offers"
    print(f"Segment Name: {segment_name}")
    print(f"Recommended Marketing Strategy: {marketing_strategy}")

# Visualize segments in 3D space using RFM variables
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

scatter = ax.scatter(customer_data['Recency'], 
                     customer_data['Frequency'], 
                     customer_data['Monetary'],
                     c=customer_data['Cluster'],
                     cmap='viridis',
                     s=30,
                     alpha=0.7)

ax.set_xlabel('Recency (days)')
ax.set_ylabel('Frequency (purchases)')
ax.set_zlabel('Monetary (avg value)')
ax.set_title('Customer Segments in RFM Space')

legend = ax.legend(*scatter.legend_elements(), title="Clusters")
ax.add_artist(legend)

plt.tight_layout()
plt.show()


# Create a 2D visualization with bubble chart
plt.figure(figsize=(12, 8))

for cluster in range(k):
    cluster_data = customer_data[customer_data['Cluster'] == cluster]
    
    # Calculate bubble sizes based on monetary value
    sizes = cluster_data['Monetary'] / customer_data['Monetary'].max() * 200 + 20
    
    plt.scatter(cluster_data['Recency'], 
               cluster_data['Frequency'], 
               s=sizes,
               alpha=0.6,
               label=f'Cluster {cluster}')

plt.xlabel('Recency (days since last purchase)')
plt.ylabel('Frequency (number of purchases)')
plt.title('Customer Segmentation: Recency vs Frequency (Bubble Size = Monetary Value)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()


# Create a heatmap of clusters across Age and Tenure
heatmap_data = pd.crosstab(
    pd.cut(customer_data['Age'], bins=10),
    pd.cut(customer_data['Tenure'], bins=10),
    values=customer_data['Cluster'],
    aggfunc='mean'
)

plt.figure(figsize=(12, 10))
sns.heatmap(heatmap_data, cmap='viridis', annot=True, fmt='.1f', cbar_kws={'label': 'Average Cluster'})
plt.title('Cluster Distribution Across Age and Tenure')
plt.xlabel('Tenure (years)')
plt.ylabel('Age (years)')
plt.tight_layout()
plt.show()




