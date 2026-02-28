import re
import string
import email
from email.parser import Parser
from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
import numpy as np
# Download necessary NLTK resources
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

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

# Example usage
raw_email = """From: sender@example.com
To: recipient@example.com
Subject: Special Offer - 50% Off!

Get our amazing product now for just $99.99!
Limited time offer.
Click here: http://example.com/offer
"""

processed = preprocess_email(raw_email)
print("Subject:", processed['subject'])
print("Clean Text:", processed['clean_text'])
print("Tokens:", tokenize_text(processed['clean_text'], remove_stopwords=True))
