import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class UserBasedCF:
    def __init__(self):
        self.user_item_matrix = None
        self.user_similarity = None
        self.item_indices = None
        self.user_indices = None
    
    def fit(self, ratings_data):
        """
        Train the recommender with ratings data
        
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
        
        # Calculate user similarity matrix
        self.user_similarity = cosine_similarity(self.user_item_matrix)
        
        return self
    
    def recommend(self, user_id, top_n=5, n_neighbors=10):
        """
        Generate recommendations for a user
        
        user_id: ID of the user to recommend for
        top_n: Number of recommendations to generate
        n_neighbors: Number of similar users to consider
        """
        # Check if user exists
        if user_id not in self.user_indices:
            return pd.DataFrame(columns=['item_id', 'predicted_rating'])
        
        user_idx = self.user_indices[user_id]
        user_row = self.user_item_matrix.iloc[user_idx]
        
        # Find items the user hasn't rated
        unrated_items = user_row[user_row == 0].index
        
        if len(unrated_items) == 0:
            return pd.DataFrame(columns=['item_id', 'predicted_rating'])
        
        # Get similarity scores for this user with all others
        similarities = self.user_similarity[user_idx]
        
        # Find most similar users
        similar_users = np.argsort(similarities)[::-1][1:n_neighbors+1]  # Exclude the user itself
        
        # Calculate predicted ratings for unrated items
        predictions = []
        
        for item_id in unrated_items:
            item_idx = self.item_indices[item_id]
            item_col = self.user_item_matrix.iloc[:, item_idx]
            
            # Get ratings from similar users who rated this item
            neighbor_ratings = []
            neighbor_similarities = []
            
            for neighbor_idx in similar_users:
                rating = self.user_item_matrix.iloc[neighbor_idx, item_idx]
                if rating > 0:  # Only consider if the neighbor rated the item
                    neighbor_ratings.append(rating)
                    neighbor_similarities.append(similarities[neighbor_idx])
            
            # If no similar user rated this item, skip
            if len(neighbor_ratings) == 0:
                continue
            
            # Calculate weighted average rating
            weighted_sum = sum(r * s for r, s in zip(neighbor_ratings, neighbor_similarities))
            sum_similarities = sum(neighbor_similarities)
            
            if sum_similarities > 0:
                predicted_rating = weighted_sum / sum_similarities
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

# Initialize and train recommender
user_cf = UserBasedCF()
user_cf.fit(ratings_data)

# Get recommendations for user 1
recommendations = user_cf.recommend(1, top_n=2, n_neighbors=2)
print("Recommendations for user 1:")
print(recommendations)

