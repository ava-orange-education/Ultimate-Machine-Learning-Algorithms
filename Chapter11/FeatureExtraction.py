from sklearn.feature_extraction.text import CountVectorizer
import email
from email.parser import Parser
import string
import nltk 
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer

def clean_text(text):
    """
    Clean and normalize text.
    
    Parameters:
    text (str): Input text
    
    Returns:
    str: Cleaned text
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+', ' url ', text)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', ' email ', text)
    
    # Remove currency symbols and numbers
    text = re.sub(r'[$€£¥]|\d+', ' money ', text)
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def tokenize_text(text, remove_stopwords=True, stemming=False, lemmatization=False):
    """
    Tokenize text with options for stopword removal, stemming, and lemmatization.
    
    Parameters:
    text (str): Input text
    remove_stopwords (bool): Whether to remove stopwords
    stemming (bool): Whether to apply stemming
    lemmatization (bool): Whether to apply lemmatization
    
    Returns:
    list: List of tokens
    """
    # Tokenize
    tokens = nltk.word_tokenize(text)
    
    # Remove stopwords
    if remove_stopwords:
        stop_words = set(stopwords.words('english'))
        tokens = [token for token in tokens if token not in stop_words]
    
    # Apply stemming
    if stemming:
        stemmer = PorterStemmer()
        tokens = [stemmer.stem(token) for token in tokens]
    
    # Apply lemmatization
    if lemmatization:
        lemmatizer = WordNetLemmatizer()
        tokens = [lemmatizer.lemmatize(token) for token in tokens]
    
    return tokens

def preprocess_email(raw_email):
    """
    Preprocess a raw email into clean text.
    
    Parameters:
    raw_email (str): Raw email content including headers, HTML, etc.
    
    Returns:
    dict: Dictionary containing extracted email parts and clean text
    """
    # Parse the email
    parsed_email = email.message_from_string(raw_email)
    
    # Extract email parts
    result = {
        'subject': parsed_email.get('Subject', ''),
        'from': parsed_email.get('From', ''),
        'to': parsed_email.get('To', ''),
        'body_text': '',
        'clean_text': ''
    }
    
    # Get the body content
    if parsed_email.is_multipart():
        for part in parsed_email.walk():
            content_type = part.get_content_type()
            content_disposition = str(part.get('Content-Disposition'))
            
            # Skip attachments
            if 'attachment' in content_disposition:
                continue
                
            # Get text content
            if content_type == 'text/plain':
                result['body_text'] += part.get_payload(decode=True).decode('utf-8', errors='ignore')
            elif content_type == 'text/html':
                html_content = part.get_payload(decode=True).decode('utf-8', errors='ignore')
                soup = BeautifulSoup(html_content, 'html.parser')
                result['body_text'] += soup.get_text()
    else:
        # If the email is not multipart
        content_type = parsed_email.get_content_type()
        if content_type == 'text/plain':
            result['body_text'] = parsed_email.get_payload(decode=True).decode('utf-8', errors='ignore')
        elif content_type == 'text/html':
            html_content = parsed_email.get_payload(decode=True).decode('utf-8', errors='ignore')
            soup = BeautifulSoup(html_content, 'html.parser')
            result['body_text'] = soup.get_text()
    
    # Combine subject and body for text processing
    combined_text = result['subject'] + " " + result['body_text']
    
    # Clean the text
    result['clean_text'] = clean_text(combined_text)
    
    return result

def extract_bow_features(emails, max_features=1000, ngram_range=(1, 1), binary=False):
    """
    Extract Bag of Words features from a list of emails.
    
    Parameters:
    emails (list): List of preprocessed email texts
    max_features (int): Maximum number of features to extract
    ngram_range (tuple): Range of n-grams to extract (e.g., (1,2) for unigrams and bigrams)
    binary (bool): Whether to use binary features (presence/absence) instead of counts
    
    Returns:
    tuple: (feature matrix, feature names)
    """
    vectorizer = CountVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        binary=binary
    )
    
    features = vectorizer.fit_transform(emails)
    feature_names = vectorizer.get_feature_names_out()
    
    return features, feature_names, vectorizer

# Example usage
emails = [
    "Get our amazing product now for just money!",
    "Meeting scheduled for tomorrow at 2pm",
    "Claim your prize money now! Click url"
]

features, feature_names, vectorizer = extract_bow_features(emails, max_features=100)
print("Feature matrix shape:", features.shape)
print("First 10 feature names:", feature_names[:10])
print("Feature matrix:")
print(features.toarray())



def extract_tfidf_features(emails, max_features=1000, ngram_range=(1, 1), min_df=2):
    """
    Extract TF-IDF features from a list of emails.
    
    Parameters:
    emails (list): List of preprocessed email texts
    max_features (int): Maximum number of features to extract
    ngram_range (tuple): Range of n-grams to extract
    min_df (int): Minimum document frequency for a term to be included
    
    Returns:
    tuple: (feature matrix, feature names)
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=True  # Apply sublinear scaling (log scaling) to term frequencies
    )
    
    features = vectorizer.fit_transform(emails)
    feature_names = vectorizer.get_feature_names_out()
    
    return features, feature_names, vectorizer

# Example usage
tfidf_features, tfidf_feature_names, tfidf_vectorizer = extract_tfidf_features(emails, max_features=100)
print("\nTF-IDF Feature matrix shape:", tfidf_features.shape)
print("First 10 TF-IDF feature names:", tfidf_feature_names[:10])
print("TF-IDF Feature matrix:")
print(tfidf_features.toarray())

import numpy as np
import re

def extract_email_specific_features(raw_emails):
    """
    Extract email-specific features that might indicate spam.
    
    Parameters:
    raw_emails (list): List of raw email content
    
    Returns:
    numpy.ndarray: Matrix of email-specific features
    """
    features = []
    
    for raw_email in raw_emails:
        email_features = {}
        processed = preprocess_email(raw_email)
        
        # Feature 1: Email contains "urgency" keywords
        urgency_words = ['urgent', 'immediately', 'now', 'limited time', 'act now', 'hurry']
        email_features['has_urgency'] = any(word in processed['clean_text'] for word in urgency_words)
        
        # Feature 2: Email contains "money" keywords
        money_words = ['money', 'cash', 'dollars', 'price', 'offer', 'discount', 'free']
        email_features['has_money_terms'] = any(word in processed['clean_text'] for word in money_words)
        
        # Feature 3: Number of URLs
        email_features['url_count'] = len(re.findall(r'http\S+', processed['body_text']))
        
        # Feature 4: Number of currency symbols
        email_features['currency_symbol_count'] = len(re.findall(r'[$€£¥]', processed['body_text']))
        
        # Feature 5: Text has all caps sections
        email_features['has_all_caps'] = bool(re.search(r'\b[A-Z]{5,}\b', processed['body_text']))
        
        # Feature 6: Subject has exclamation marks
        email_features['subject_has_exclamation'] = '!' in processed['subject']
        
        # Feature 7: Length of the email
        email_features['email_length'] = len(processed['body_text'])
        
        # Feature 8: Ratio of HTML to text
        if 'html' in raw_email.lower() and len(processed['body_text']) > 0:
            email_features['html_to_text_ratio'] = raw_email.lower().count('<') / len(processed['body_text'])
        else:
            email_features['html_to_text_ratio'] = 0
        
        # Feature 9: Number of misspelled words (simple approximation)
        # In a real system, you would use a proper spell checker
        common_words = set(['the', 'and', 'to', 'of', 'a', 'in', 'is', 'it', 'you', 'that'])
        tokens = tokenize_text(processed['clean_text'], remove_stopwords=False)
        email_features['misspelled_count'] = len([t for t in tokens if len(t) > 3 and t not in common_words])
        
        features.append(list(email_features.values()))
    
    return np.array(features)

# Example raw emails
raw_emails = [
    """From: sender@example.com
    To: recipient@example.com
    Subject: URGENT: Claim your $500 now!!!
    
    YOU HAVE WON $500! This is a LIMITED TIME offer.
    Click here to claim: http://example.com/claim
    """,
    
    """From: colleague@company.com
    To: recipient@company.com
    Subject: Meeting notes from yesterday
    
    Hi team,
    
    Attached are the notes from yesterday's meeting. Please review before our follow-up on Friday.
    
    Regards,
    Jane
    """
]

# Extract email-specific features
email_features = extract_email_specific_features(raw_emails)
print("\nEmail-specific features:")
print(email_features)


from sklearn.feature_extraction.text import CountVectorizer

def extract_char_features(emails, ngram_range=(2, 5), max_features=1000):
    """
    Extract character n-gram features from emails.
    
    Parameters:
    emails (list): List of preprocessed email texts
    ngram_range (tuple): Range of character n-grams to extract
    max_features (int): Maximum number of features to extract
    
    Returns:
    tuple: (feature matrix, feature names)
    """
    vectorizer = CountVectorizer(
        analyzer='char',
        ngram_range=ngram_range,
        max_features=max_features
    )
    
    features = vectorizer.fit_transform(emails)
    feature_names = vectorizer.get_feature_names_out()
    
    return features, feature_names, vectorizer

# Example usage
char_features, char_feature_names, char_vectorizer = extract_char_features(emails)
print("\nCharacter-level feature matrix shape:", char_features.shape)
print("First 10 character-level feature names:", char_feature_names[:10])
print("Character-level feature matrix:")
print(char_features.toarray())

import numpy as np
from gensim.models import Word2Vec

def extract_word_embedding_features(tokenized_emails, embedding_size=100, window=5, min_count=1):
    """
    Create and use Word2Vec embeddings for email representation.
    
    Parameters:
    tokenized_emails (list): List of tokenized emails
    embedding_size (int): Size of the word vector representations
    window (int): Maximum distance between current and predicted word
    min_count (int): Minimum word frequency to be included in the vocabulary
    
    Returns:
    tuple: (model, email embeddings)
    """
    # Train Word2Vec model
    model = Word2Vec(sentences=tokenized_emails, 
                     vector_size=embedding_size,
                     window=window,
                     min_count=min_count,
                     workers=4)
    
    # Create email embeddings by averaging word vectors
    email_embeddings = []
    
    for tokens in tokenized_emails:
        # Get vectors for each token that exists in the model's vocabulary
        token_vectors = [model.wv[token] for token in tokens if token in model.wv]
        
        # Average the vectors (if any exist)
        if token_vectors:
            email_vector = np.mean(token_vectors, axis=0)
        else:
            email_vector = np.zeros(embedding_size)
            
        email_embeddings.append(email_vector)
    
    return model, np.array(email_embeddings)

# Tokenize our example emails
tokenized_emails = [tokenize_text(email) for email in emails]

# Train Word2Vec and get email embeddings
word2vec_model, email_embeddings = extract_word_embedding_features(tokenized_emails, embedding_size=10)

print("\nWord2Vec vocabulary size:", len(word2vec_model.wv))
print("Email embedding matrix shape:", email_embeddings.shape)
print("First email embedding vector:", email_embeddings[0])

import numpy as np
from scipy.sparse import hstack, csr_matrix

def combine_features(feature_matrices):
    """
    Combine multiple feature matrices.
    
    Parameters:
    feature_matrices (list): List of feature matrices (sparse or dense)
    
    Returns:
    scipy.sparse.csr_matrix: Combined feature matrix
    """
    # Convert dense matrices to sparse if needed
    sparse_matrices = []
    
    for matrix in feature_matrices:
        if isinstance(matrix, np.ndarray):
            sparse_matrices.append(csr_matrix(matrix))
        else:
            sparse_matrices.append(matrix)
    
    # Combine horizontally
    combined = hstack(sparse_matrices)
    
    return combined

# Combine TF-IDF features and email-specific features
# For demonstration, we'll create a smaller feature matrix for email-specific features
email_specific_features = np.random.rand(tfidf_features.shape[0], 5)  # 5 email-specific features

combined_features = combine_features([tfidf_features, csr_matrix(email_specific_features)])
print("\nCombined feature matrix shape:", combined_features.shape)




