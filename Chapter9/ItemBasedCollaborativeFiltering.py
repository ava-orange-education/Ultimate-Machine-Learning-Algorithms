import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class ItemBasedCF:
    def __init__(self):
        self.user_item_matrix = None
        self.item_similarity = None
        self.item_indices = None
    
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
        self.item_indices = {item: i for i, item in enumerate(self.user_item_matrix.columns)}
        
        # Calculate item similarity matrix
        # Note: Transpose to get item-item similarities
        self.item_similarity = cosine_similarity(self.user_item_matrix.T)
        
        return self
    
    def recommend(self, user_id, top_n=5):
        """
        Generate recommendations for a user
        
        user_id: ID of the user to recommend for
        top_n: Number of recommendations to generate
        """
        # Check if user exists
        if user_id not in self.user_item_matrix.index:
            return pd.DataFrame(columns=['item_id', 'predicted_rating'])
        
        # Get user's ratings
        user_ratings = self.user_item_matrix.loc[user_id]
        
        # Find items the user has already rated
        rated_items = user_ratings[user_ratings > 0].index
        rated_item_indices = [self.item_indices[item] for item in rated_items]
        
        # Find items the user hasn't rated
        unrated_items = user_ratings[user_ratings == 0].index
        
        if len(unrated_items) == 0 or len(rated_items) == 0:
            return pd.DataFrame(columns=['item_id', 'predicted_rating'])
        
        # Calculate predicted ratings for unrated items
        predictions = []
        
        for unrated_item in unrated_items:
            unrated_idx = self.item_indices[unrated_item]
            
            # Get similarities between this item and all rated items
            similarities = [self.item_similarity[unrated_idx][rated_idx] 
                           for rated_idx in rated_item_indices]
            
            # Get user's ratings for rated items
            ratings = [user_ratings[item] for item in rated_items]
            
            # Calculate weighted average
            weighted_sum = sum(r * s for r, s in zip(ratings, similarities))
            sum_similarities = sum(similarities)
            
            if sum_similarities > 0:
                predicted_rating = weighted_sum / sum_similarities
                predictions.append((unrated_item, predicted_rating))
        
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
item_cf = ItemBasedCF()
item_cf.fit(ratings_data)

# Get recommendations for user 1
recommendations = item_cf.recommend(1, top_n=2)
print("Item-Based CF Recommendations for user 1:")
print(recommendations)

