import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse.linalg import svds
import os
import zipfile
import urllib.request

# Load Movie Lens Dataset
data_dir = './movielens_data'
os.makedirs(data_dir, exist_ok=True)

url = 'http://files.grouplens.org/datasets/movielens/ml-1m.zip'
zip_path = os.path.join(data_dir, 'ml-1m.zip')
extract_path = os.path.join(data_dir, 'ml-1m')

# Download if not already present
if not os.path.exists(extract_path):
    print("Downloading MovieLens 1M dataset...")
    urllib.request.urlretrieve(url, zip_path)
    
    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(data_dir)
    print("Download complete!")
else:
    print("Dataset already exists, skipping download...")

# Load MovieLens 1M data
movies_path = os.path.join(extract_path, 'movies.dat')
ratings_path = os.path.join(extract_path, 'ratings.dat')
movies = pd.read_csv(
    movies_path,
    sep='::',
    engine='python',
    header=None,
    names=['movieId', 'title', 'genres'],
    encoding='latin-1'
)
ratings = pd.read_csv(
    ratings_path,
    sep='::',
    engine='python',
    header=None,
    names=['userId', 'movieId', 'rating', 'timestamp'],
    encoding='latin-1'
)
# Display basic info
print("Movies dataset shape:", movies.shape)
print("Ratings dataset shape:", ratings.shape)
Movies dataset shape: (3883, 3)
Ratings dataset shape: (1000209, 4)
# Explore rating distribution
plt.figure(figsize=(10, 6))
sns.countplot(x='rating', data=ratings)
plt.title('Rating Distribution')
plt.xlabel('Rating')
plt.ylabel('Count')
plt.show()


# Plot the number of ratings per movie (top 20)
plt.figure(figsize=(12, 6))
movie_stats = ratings.groupby('movieId')['rating'].agg(['count', 'mean'])
movie_stats['count'].sort_values(ascending=False)[:20].plot(kind='bar')
plt.title('Number of Ratings per Movie (Top 20)')
plt.xlabel('Movie ID')
plt.ylabel('Number of Ratings')
plt.tight_layout()
plt.show()

# Plot average rating vs. number of ratings
plt.figure(figsize=(10, 6))
sns.scatterplot(x='count', y='mean', data=movie_stats, alpha=0.5)
plt.title('Average Rating vs. Number of Ratings')
plt.xlabel('Number of Ratings')
plt.ylabel('Average Rating')
plt.xscale('log')  # Use log scale for better visualization
plt.show()


import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class MovieContentRecommender:
    def __init__(self):
        self.movies = None
        self.tfidf_matrix = None
        self.cosine_sim = None
        self.indices = None
    
    def fit(self, movies_df):
        """Train the recommender with movie data"""
        self.movies = movies_df.copy()
        
        # Extract year from title and create a separate column
        self.movies['year'] = self.movies['title'].str.extract(r'\((\d{4})\)').fillna('0')
        
        # Process genres
        self.movies['genres'] = self.movies['genres'].fillna('')
        
        # Create a combined features string
        self.movies['soup'] = self.movies.apply(lambda x: self._create_soup(x), axis=1)
        
        # Create TF-IDF vectors
        tfidf = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = tfidf.fit_transform(self.movies['soup'])
        
        # Calculate cosine similarity matrix
        self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)
        
        # Map indices to movie IDs for faster lookup
        self.indices = pd.Series(self.movies.index, index=self.movies['movieId']).drop_duplicates()
        
        return self
    
    def _create_soup(self, x):
        """Create a feature soup for a movie"""
        # Give more weight to genres by repeating
        return (
            x['genres'].replace('|', ' ') + ' ' + 
            x['genres'].replace('|', ' ') + ' ' + 
            x['year'] + ' ' + x['year']
        )
    
    def recommend(self, movie_id, top_n=10):
        """Generate recommendations for a movie"""
        # Check if movie exists
        if movie_id not in self.indices:
            return pd.DataFrame()
        
        # Get the movie index
        idx = self.indices[movie_id]
        
        # Get similarity scores
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        
        # Sort by similarity
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get top N similar movies (excluding the movie itself)
        sim_scores = sim_scores[1:top_n+1]
        
        # Get movie indices
        movie_indices = [i[0] for i in sim_scores]
        
        # Return recommendations
        recommendations = self.movies.iloc[movie_indices][['movieId', 'title', 'genres']]
        recommendations['similarity'] = [score for _, score in sim_scores]
        
        return recommendations
    
    def build_user_profile(self, user_ratings):
        """
        Build a user profile based on rated movies
        
        user_ratings: DataFrame with columns 'userId', 'movieId', 'rating'
        """
        # Filter ratings for this user
        if len(user_ratings) == 0:
            return None
        
        # Initialize profile vector
        profile = np.zeros(self.tfidf_matrix.shape[1])
        
        # Get movies rated by the user that exist in our dataset
        rated_indices = []
        weights = []
        
        for _, row in user_ratings.iterrows():
            movie_id = row['movieId']
            rating = row['rating']
            
            if movie_id in self.indices:
                idx = self.indices[movie_id]
                rated_indices.append(idx)
                
                # Convert rating to weight (1-5 scale to -1 to 1 scale)
                weight = (rating - 3) / 2
                weights.append(weight)
        
        # If no rated movies found in our dataset
        if len(rated_indices) == 0:
            return None
        
        # Build profile as weighted average of movie feature vectors
        for idx, weight in zip(rated_indices, weights):
            profile += weight * self.tfidf_matrix[idx].toarray()[0]
        
        profile = profile / len(rated_indices)
        
        return profile
    
    def recommend_for_user(self, user_profile, top_n=10, exclude_rated=None):
        """
        Generate recommendations based on user profile
        
        user_profile: User profile vector
        top_n: Number of recommendations
        exclude_rated: List of movie IDs to exclude
        """
        if user_profile is None:
            return pd.DataFrame()
        
        # Calculate similarity between user profile and all movies
        user_profile = user_profile.reshape(1, -1)
        sim_scores = cosine_similarity(user_profile, self.tfidf_matrix).flatten()
        
        # Create a DataFrame with movies and similarity scores
        sim_df = pd.DataFrame({
            'movieId': self.movies['movieId'],
            'similarity': sim_scores
        })
        
        # Exclude already rated movies
        if exclude_rated is not None:
            sim_df = sim_df[~sim_df['movieId'].isin(exclude_rated)]
        
        # Get top N recommendations
        sim_df = sim_df.sort_values('similarity', ascending=False).head(top_n)
        
        # Merge with movie details
        recommendations = pd.merge(sim_df, self.movies[['movieId', 'title', 'genres']], on='movieId')
        
        return recommendations
# Usage example (assuming we have loaded the MovieLens dataset)
content_recommender = MovieContentRecommender()
content_recommender.fit(movies)
movie_recommendations = content_recommender.recommend(movie_id=1, top_n=5)
movie_recommendations



import pandas as pd
import numpy as np
from scipy.sparse.linalg import svds

class MovieCollaborativeRecommender:
    def __init__(self, n_factors=50):
        self.n_factors = n_factors
        self.user_item_matrix = None
        self.user_factors = None
        self.sigma = None
        self.item_factors = None
        self.movie_lookup = None
        self.movies = None
        self.user_means = None
        self.predictions_df = None
    
    def fit(self, ratings_df, movies_df):
        """Train the recommender with ratings data"""
        self.movies = movies_df
        
        # Create pivot table of user-item ratings
        self.user_item_matrix = ratings_df.pivot(
            index='userId',
            columns='movieId',
            values='rating'
        ).fillna(0)
        
        # Store movie lookup for faster access
        self.movie_lookup = {
            movie_id: {'title': title, 'genres': genres}
            for movie_id, title, genres in zip(
                movies_df['movieId'], 
                movies_df['title'], 
                movies_df['genres']
            )
        }
        
        # Calculate user means
        self.user_means = self.user_item_matrix.mean(axis=1)
        
        # Normalize ratings by subtracting user means
        ratings_centered = self.user_item_matrix.values - self.user_means.values.reshape(-1, 1)
        
        # Apply SVD
        U, sigma, Vt = svds(ratings_centered, k=min(self.n_factors, min(ratings_centered.shape)-1))
        
        # Sort by singular values for stability
        idx = np.argsort(-sigma)
        sigma = sigma[idx]
        U = U[:, idx]
        Vt = Vt[idx, :]
        
        # Store factorized matrices
        self.user_factors = U
        self.sigma = np.diag(sigma)
        self.item_factors = Vt
        
        # Precompute all predictions
        self._precompute_predictions()
        
        return self
    
    def _precompute_predictions(self):
        """Precompute all user-item predictions"""
        # Reconstruct the rating matrix with the factorized matrices
        all_predictions = np.dot(
            np.dot(self.user_factors, self.sigma), 
            self.item_factors
        )
        
        # Add user means back
        all_predictions = all_predictions + self.user_means.values.reshape(-1, 1)
        
        # Convert to dataframe for easier manipulation
        self.predictions_df = pd.DataFrame(
            all_predictions,
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.columns
        )
    
    def recommend(self, user_id, top_n=10):
        """Generate recommendations for a user"""
        # Check if user exists
        if user_id not in self.predictions_df.index:
            return pd.DataFrame()
        
        # Get user's actual ratings
        user_ratings = self.user_item_matrix.loc[user_id]
        
        # Get user's predicted ratings
        user_predictions = self.predictions_df.loc[user_id]
        
        # Find movies the user hasn't rated
        unrated_movies = user_ratings[user_ratings == 0].index
        
        # Get predictions for unrated movies
        recommendations = user_predictions[unrated_movies].sort_values(ascending=False).head(top_n)
        
        # Create a DataFrame with recommendations
        recs_df = pd.DataFrame({
            'movieId': recommendations.index,
            'predicted_rating': recommendations.values
        })
        
        # Add movie details
        recs_df['title'] = recs_df['movieId'].map(lambda x: self.movie_lookup.get(x, {}).get('title', ''))
        recs_df['genres'] = recs_df['movieId'].map(lambda x: self.movie_lookup.get(x, {}).get('genres', ''))
        
        return recs_df
    
    def predict(self, user_id, movie_id):
        """Predict rating for a specific user-movie pair"""
        # Check if user and movie exist
        if (user_id not in self.predictions_df.index or 
            movie_id not in self.predictions_df.columns):
            return None
        
        return self.predictions_df.loc[user_id, movie_id]
# Usage example
collab_recommender = MovieCollaborativeRecommender(n_factors=50)
collab_recommender.fit(ratings, movies)
user_recommendations = collab_recommender.recommend(user_id=1, top_n=5)
user_recommendations

import pandas as pd
import numpy as np

class HybridMovieRecommender:
    def __init__(self, content_weight=0.4):
        self.content_recommender = None
        self.collaborative_recommender = None
        self.content_weight = content_weight
        self.collab_weight = 1 - content_weight
    
    def fit(self, ratings_df, movies_df):
        """Train all component recommenders"""
        # Initialize and train content-based recommender
        self.content_recommender = MovieContentRecommender()
        self.content_recommender.fit(movies_df)
        
        # Initialize and train collaborative recommender
        self.collaborative_recommender = MovieCollaborativeRecommender(n_factors=50)
        self.collaborative_recommender.fit(ratings_df, movies_df)
        
        return self
    
    def recommend(self, user_id, top_n=10):
        """Generate hybrid recommendations for a user"""
        # Get user ratings
        user_ratings = ratings[ratings['userId'] == user_id]
        rated_movie_ids = user_ratings['movieId'].tolist()
        
        # Get content-based recommendations
        user_profile = self.content_recommender.build_user_profile(user_ratings)
        if user_profile is not None:
            content_recs = self.content_recommender.recommend_for_user(
                user_profile, 
                top_n=top_n*2, 
                exclude_rated=rated_movie_ids
            )
        else:
            content_recs = pd.DataFrame(columns=['movieId', 'similarity'])
        
        # Get collaborative filtering recommendations
        collab_recs = self.collaborative_recommender.recommend(user_id, top_n=top_n*2)
        
        # Combine recommendations
        content_dict = {}
        if not content_recs.empty:
            # Normalize content similarity scores (from -1:1 to 0:1)
            content_recs['norm_similarity'] = (content_recs['similarity'] + 1) / 2
            content_dict = dict(zip(content_recs['movieId'], content_recs['norm_similarity']))
        
        collab_dict = {}
        if not collab_recs.empty:
            # Normalize predicted ratings (from 0:5 to 0:1)
            collab_recs['norm_rating'] = collab_recs['predicted_rating'] / 5.0
            collab_dict = dict(zip(collab_recs['movieId'], collab_recs['norm_rating']))
        
        # Calculate hybrid scores
        hybrid_scores = {}
        
        # Add content-based scores
        for movie_id, score in content_dict.items():
            hybrid_scores[movie_id] = self.content_weight * score
        
        # Add collaborative filtering scores
        for movie_id, score in collab_dict.items():
            if movie_id in hybrid_scores:
                hybrid_scores[movie_id] += self.collab_weight * score
            else:
                hybrid_scores[movie_id] = self.collab_weight * score
        
        # Sort by score and get top N
        top_movies = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
        
        # Create recommendations DataFrame
        if not top_movies:
            return pd.DataFrame()
            
        recs_df = pd.DataFrame(top_movies, columns=['movieId', 'hybrid_score'])
        
        # Add movie details
        movie_details = movies[movies['movieId'].isin(recs_df['movieId'])]
        recommendations = pd.merge(recs_df, movie_details, on='movieId')
        
        return recommendations
# Usage example
hybrid_recommender = HybridMovieRecommender(content_weight=0.4)
hybrid_recommender.fit(ratings, movies)
hybrid_recommendations = hybrid_recommender.recommend(user_id=1, top_n=10)
hybrid_recommendations
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

def evaluate_recommenders(ratings, movies, test_ratio=0.2):
    """Evaluate different recommendation approaches"""
    # Split data into training and testing sets
    train_data, test_data = train_test_split(
        ratings, 
        test_size=test_ratio, 
        stratify=ratings['userId'],
        random_state=42
    )
    train_data = train_data[:10000]
    test_data = test_data[:1000]

    print(f"Training data: {len(train_data)} ratings")
    print(f"Testing data: {len(test_data)} ratings")
    
    # Initialize recommenders
    content_recommender = MovieContentRecommender()
    content_recommender.fit(movies)
    
    collab_recommender = MovieCollaborativeRecommender(n_factors=50)
    collab_recommender.fit(train_data, movies)
    
    hybrid_recommender = HybridMovieRecommender(content_weight=0.4)
    hybrid_recommender.fit(train_data, movies)
    
    # Evaluate using RMSE
    collab_predictions = []
    content_predictions = []
    hybrid_predictions = []
    actual_ratings = []
    
    # Process each test rating
    for _, row in test_data.iterrows():
        user_id = row['userId']
        movie_id = row['movieId']
        rating = row['rating']
        
        # Get collaborative prediction
        collab_pred = collab_recommender.predict(user_id, movie_id)
        if collab_pred is not None:
            collab_predictions.append(collab_pred)
            actual_ratings.append(rating)
            
            # For this sample also get content and hybrid predictions
            # Get user ratings for content-based profile
            user_ratings = train_data[train_data['userId'] == user_id]
            
            # Build user profile
            user_profile = content_recommender.build_user_profile(user_ratings)
            
            if user_profile is not None and movie_id in content_recommender.indices:
                # Get content-based prediction
                movie_idx = content_recommender.indices[movie_id]
                content_sim = cosine_similarity(
                    user_profile.reshape(1, -1), 
                    content_recommender.tfidf_matrix[movie_idx].reshape(1, -1)
                )[0][0]
                
                # Convert similarity (-1 to 1) to rating scale (1 to 5)
                content_pred = (content_sim + 1) * 2 + 1
                content_predictions.append(content_pred)
                
                # Calculate hybrid prediction
                hybrid_pred = (
                    hybrid_recommender.content_weight * content_pred + 
                    hybrid_recommender.collab_weight * collab_pred
                )
                hybrid_predictions.append(hybrid_pred)
    
    # Calculate RMSE
    collab_rmse = np.sqrt(mean_squared_error(actual_ratings, collab_predictions))
    
    if content_predictions:
        content_rmse = np.sqrt(mean_squared_error(actual_ratings[:len(content_predictions)], content_predictions))
        hybrid_rmse = np.sqrt(mean_squared_error(actual_ratings[:len(hybrid_predictions)], hybrid_predictions))
        
        print(f"Content-Based RMSE: {content_rmse:.4f}")
        print(f"Collaborative Filtering RMSE: {collab_rmse:.4f}")
        print(f"Hybrid RMSE: {hybrid_rmse:.4f}")
    else:
        print(f"Collaborative Filtering RMSE: {collab_rmse:.4f}")
        print("Not enough data for content-based evaluation")
    
    # Optimize hybrid weight
    if content_predictions:
        best_weight = 0
        best_rmse = float('inf')
        
        for weight in np.arange(0, 1.1, 0.1):
            hybrid_preds = []
            for cp, clp in zip(content_predictions, collab_predictions[:len(content_predictions)]):
                hybrid_preds.append(weight * cp + (1-weight) * clp)
            
            hybrid_rmse = np.sqrt(mean_squared_error(actual_ratings[:len(content_predictions)], hybrid_preds))
            
            if hybrid_rmse < best_rmse:
                best_rmse = hybrid_rmse
                best_weight = weight
        
        print(f"Optimal content weight: {best_weight:.2f}, RMSE: {best_rmse:.4f}")
    
    return {
        'collaborative_rmse': collab_rmse,
        'content_rmse': content_rmse if content_predictions else None,
        'hybrid_rmse': hybrid_rmse if hybrid_predictions else None,
        'optimal_content_weight': best_weight if content_predictions else None
    }

# Run evaluation
evaluation_results = evaluate_recommenders(ratings, movies, test_ratio=0.2)

