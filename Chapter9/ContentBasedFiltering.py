import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sample movie data
movies_data = {
    'movie_id': [1, 2, 3, 4, 5],
    'title': ['The Shawshank Redemption', 'The Godfather', 'Pulp Fiction', 
              'The Dark Knight', 'Fight Club'],
    'plot': ['Two imprisoned men bond over a number of years, finding solace and eventual redemption through acts of common decency.',
             'The aging patriarch of an organized crime dynasty transfers control of his clandestine empire to his reluctant son.',
             'The lives of two mob hitmen, a boxer, a gangster and his wife, and a pair of diner bandits intertwine in four tales of violence and redemption.',
             'When the menace known as the Joker wreaks havoc and chaos on the people of Gotham, Batman must accept one of the greatest psychological and physical tests of his ability to fight injustice.',
             'An insomniac office worker and a devil-may-care soapmaker form an underground fight club that evolves into something much, much more.'],
    'genres': ['Drama', 'Crime, Drama', 'Crime, Drama', 'Action, Crime, Drama', 'Drama']
}

movies_df = pd.DataFrame(movies_data)

# Create TF-IDF vectors based on movie plots
tfidf_vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf_vectorizer.fit_transform(movies_df['plot'])

print("TF-IDF matrix shape:", tfidf_matrix.shape)
print("Features (words):", tfidf_vectorizer.get_feature_names_out()[:10], "...")

# Compute similarity between movies
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
print("\nSimilarity matrix:")
print(cosine_sim)

# Function to recommend similar movies
def get_recommendations(movie_title, cosine_sim=cosine_sim):
    # Get the index of the movie
    idx = movies_df[movies_df['title'] == movie_title].index[0]
    
    # Get similarity scores with all movies
    sim_scores = list(enumerate(cosine_sim[idx]))
    
    # Sort movies based on similarity scores
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    # Get top 5 similar movies (excluding the movie itself)
    sim_scores = sim_scores[1:5]
    
    # Get movie indices
    movie_indices = [i[0] for i in sim_scores]
    
    # Return movie titles and similarity scores
    return [(movies_df['title'].iloc[i], sim_scores[j][1]) for j, i in enumerate(movie_indices)]

# Get recommendations for "The Dark Knight"
recommendations = get_recommendations("The Dark Knight")
print("\nRecommendations for 'The Dark Knight':")
for movie, score in recommendations:
    print(f"{movie}: {score:.4f}")

