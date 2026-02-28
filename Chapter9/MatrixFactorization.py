import pandas as pd
import numpy as np
from scipy.sparse.linalg import svds

class MatrixFactorizationCF:
    def __init__(self, n_factors=20):
        self.n_factors = n_factors
        self.user_item_matrix = None
        self.user_features = None
        self.sigma = None
        self.item_features = None
        self.user_indices = None
        self.item_indices = None
        self.user_means = None
    
    def fit(self, ratings_data):
        """
        Train the recommender using matrix factorization
        
        ratings_data: DataFrame with columns 'user_id', 'item_id', 'rating'
        """
        # Create user-item matrix
        self.user_item_matrix = ratings_data.pivot(
            index='user_id', 
            columns='item_id', 
            values='rating'
        ).fillna(0)
        
        # Store indices for mapping
        self.user_indices = {user: i for i, user in enumerate(self.user_item_matrix.index)}
        self.item_indices = {item: i for i, item in enumerate(self.user_item_matrix.columns)}
        
        # Calculate user rating means and normalize
        self.user_means = self.user_item_matrix.mean(axis=1)
        ratings_centered = self.user_item_matrix.values - self.user_means.values.reshape(-1, 1)
        
        # Apply SVD
        U, sigma, Vt = svds(ratings_centered, k=min(self.n_factors, min(ratings_centered.shape) - 1))
        
        # Store the factorized matrices
        self.user_features = U
        self.sigma = np.diag(sigma)
        self.item_features = Vt
        
        return self
    
    def predict(self, user_id, item_id):
        """Predict rating for a specific user-item pair"""
        # Check if user and item exist
        if user_id not in self.user_indices or item_id not in self.item_indices:
            return None
        
        user_idx = self.user_indices[user_id]
        item_idx = self.item_indices[item_id]
        
        # Calculate predicted rating
        user_mean = self.user_means[user_id]
        user_factor = self.user_features[user_idx, :]
        item_factor = self.item_features[:, item_idx]
        
        prediction = user_mean + np.dot(np.dot(user_factor, self.sigma), item_factor)
        
        return prediction
    
    def recommend(self, user_id, top_n=5):
        """
        Generate recommendations for a user
        
        user_id: ID of the user to recommend for
        top_n: Number of recommendations to generate
        """
        # Check if user exists
        if user_id not in self.user_indices:
            return pd.DataFrame(columns=['item_id', 'predicted_rating'])
        
        # Get user's ratings
        user_idx = self.user_indices[user_id]
        user_ratings = self.user_item_matrix.iloc[user_idx]
        
        # Find items the user hasn't rated
        unrated_items = user_ratings[user_ratings == 0].index
        
        if len(unrated_items) == 0:
            return pd.DataFrame(columns=['item_id', 'predicted_rating'])
        
        # Calculate predicted ratings for all unrated items
        predictions = []
        
        for item_id in unrated_items:
            predicted_rating = self.predict(user_id, item_id)
            if predicted_rating is not None:
                predictions.append((item_id, predicted_rating))
        
        # Sort predictions and return top N
        predictions.sort(key=lambda x: x[1], reverse=True)
        top_predictions = predictions[:top_n]
        
        return pd.DataFrame(top_predictions, columns=['item_id', 'predicted_rating'])

# Example usage
# Create sample ratings data
ratings_data = pd.DataFrame({
    'user_id': [1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5],
    'item_id': [101, 102, 103, 101, 102, 104, 105, 101, 103, 104, 105, 102, 103, 105, 101, 103, 105],
    'rating': [5.0, 3.0, 4.5, 4.0, 3.5, 4.0, 2.5, 2.5, 4.5, 5.0, 3.5, 4.5, 4.0, 3.5, 3.5, 5.0, 4.0]
})


# Example usage with the same ratings_data as before
mf_cf = MatrixFactorizationCF(n_factors=2)  # Using 2 factors for this small example
mf_cf.fit(ratings_data)

# Get recommendations for user 1
recommendations = mf_cf.recommend(1, top_n=2)
print("Matrix Factorization Recommendations for user 1:")
print(recommendations)

