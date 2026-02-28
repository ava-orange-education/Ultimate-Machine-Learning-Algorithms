import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string
import email
from collections import Counter
import time

from email.parser import Parser
from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix, 
                             roc_curve, precision_recall_curve, auc)
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
from scipy.sparse import hstack, csr_matrix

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
    
def load_spam_dataset(max_emails=1000):
    """Generate synthetic spam/ham dataset."""
    np.random.seed(42)
    
    spam_subjects = [
        "URGENT: Your account needs verification",
        "You've WON our lottery! Claim now!",
        "CONGRATS! You are selected for our offer",
        "Make MONEY fast with this opportunity",
        "FREE prescription medications"
    ]
    
    spam_bodies = [
        "Click here to claim your prize! http://suspicious-link.com",
        "Send your bank details to receive your winnings!",
        "Limited time offer! Act NOW to get your FREE product",
        "You have been specially selected. Call now!",
        "This is not spam! Take advantage of this amazing deal"
    ]
    
    ham_subjects = [
        "Meeting agenda for tomorrow",
        "Project update: Q3 results",
        "Reminder: Team lunch on Friday",
        "Question about the recent presentation",
        "Follow-up on client discussion"
    ]
    
    ham_bodies = [
        "Hi team, Please find the minutes from yesterday's meeting.",
        "I've reviewed the draft and have feedback.",
        "Can we schedule a call to discuss requirements?",
        "Thanks for your help on the project.",
        "Please submit your timesheets by Friday."
    ]
    
    emails = []
    labels = []
    
    for i in range(max_emails // 2):
        subject = np.random.choice(spam_subjects)
        body = np.random.choice(spam_bodies)
        if np.random.random() > 0.5:
            subject = subject.upper()
        raw_email = f"From: sender{i}@spam.com\nSubject: {subject}\n\n{body}"
        emails.append(raw_email)
        labels.append(1)
    
    for i in range(max_emails // 2):
        subject = np.random.choice(ham_subjects)
        body = np.random.choice(ham_bodies)
        raw_email = f"From: colleague{i}@company.com\nSubject: {subject}\n\n{body}"
        emails.append(raw_email)
        labels.append(0)
    
    data = pd.DataFrame({'raw_email': emails, 'label': labels})
    return data.sample(frac=1, random_state=42).reset_index(drop=True)

print("Loading dataset...")
spam_data = load_spam_dataset(max_emails=1000)
print(f"Total emails: {len(spam_data)} | Spam: {sum(spam_data['label'])} | Ham: {len(spam_data) - sum(spam_data['label'])}\n")

print("Preprocessing emails...")
processed_emails = [preprocess_email(email) for email in spam_data['raw_email']]
spam_data['clean_text'] = [email['clean_text'] for email in processed_emails]

X_train, X_test, y_train, y_test = train_test_split(
    spam_data['clean_text'], spam_data['label'],
    test_size=0.2, random_state=42, stratify=spam_data['label']
)
print(f"Train size: {len(X_train)} | Test size: {len(X_test)}\n")



def preprocess_email(raw_email):
    """Parse and extract email components."""
    parsed_email = email.message_from_string(raw_email)
    
    result = {
        'subject': parsed_email.get('Subject', ''),
        'from': parsed_email.get('From', ''),
        'body_text': '',
        'clean_text': ''
    }
    
    if parsed_email.is_multipart():
        for part in parsed_email.walk():
            content_type = part.get_content_type()
            content_disposition = str(part.get('Content-Disposition'))
            
            if 'attachment' in content_disposition:
                continue
                
            if content_type == 'text/plain':
                result['body_text'] += part.get_payload(decode=True).decode('utf-8', errors='ignore')
            elif content_type == 'text/html':
                html_content = part.get_payload(decode=True).decode('utf-8', errors='ignore')
                soup = BeautifulSoup(html_content, 'html.parser')
                result['body_text'] += soup.get_text()
    else:
        content_type = parsed_email.get_content_type()
        if content_type == 'text/plain':
            result['body_text'] = parsed_email.get_payload(decode=True).decode('utf-8', errors='ignore')
        elif content_type == 'text/html':
            html_content = parsed_email.get_payload(decode=True).decode('utf-8', errors='ignore')
            soup = BeautifulSoup(html_content, 'html.parser')
            result['body_text'] = soup.get_text()
    
    combined_text = result['subject'] + " " + result['body_text']
    result['clean_text'] = clean_text(combined_text)
    
    return result

def clean_text(text):
    """Clean and normalize text."""
    text = text.lower()
    text = re.sub(r'http\S+', ' url ', text)
    text = re.sub(r'\S+@\S+', ' email ', text)
    text = re.sub(r'[$€£¥]|\d+', ' money ', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def tokenize_text(text, remove_stopwords=True, stemming=False):
    """Tokenize text with optional stopword removal and stemming."""
    tokens = nltk.word_tokenize(text)
    
    if remove_stopwords:
        stop_words = set(stopwords.words('english'))
        tokens = [token for token in tokens if token not in stop_words]
    
    if stemming:
        stemmer = PorterStemmer()
        tokens = [stemmer.stem(token) for token in tokens]
    
    return tokens


class EmailFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract custom email-specific features."""
    
    def fit(self, x, y=None):
        return self
    
    def transform(self, emails):
        features = np.zeros((len(emails), 5))
        
        for i, email in enumerate(emails):
            features[i, 0] = 1 if '!' in email else 0
            features[i, 1] = 1 if 'url' in email.lower() else 0
            money_terms = ['money', 'cash', 'dollar', 'free', 'offer', 'price']
            features[i, 2] = 1 if any(term in email.lower() for term in money_terms) else 0
            features[i, 3] = len(email)
            features[i, 4] = 1 if any(word.isupper() and len(word) > 2 for word in email.split()) else 0
        
        return features

def create_feature_pipeline():
    """Create feature extraction pipeline combining multiple techniques."""
    
    word_features = TfidfVectorizer(
        max_features=2000, min_df=2, max_df=0.7, 
        ngram_range=(1, 2), sublinear_tf=True
    )
    
    char_features = TfidfVectorizer(
        analyzer='char', max_features=1000, min_df=2, 
        max_df=0.7, ngram_range=(2, 5)
    )
    
    email_features = EmailFeatureExtractor()
    
    feature_union = FeatureUnion([
        ('word_features', word_features),
        ('char_features', char_features),
        ('email_features', email_features)
    ])
    
    return feature_union

print("\nExtracting features from training data...")
feature_pipeline = create_feature_pipeline()
X_train_features = feature_pipeline.fit_transform(X_train)
X_test_features = feature_pipeline.transform(X_test)

print(f"Training features shape: {X_train_features.shape}")
print(f"Test features shape: {X_test_features.shape}")
print(f"Feature types: TF-IDF words (2000) + Character n-grams (1000) + Email features (5)\n")

print("\nApplying SelectKBest with Chi-Square test...")
print("Reducing from", X_train_features.shape[1], "features to 500 best features...")

selector = SelectKBest(chi2, k=500)
X_train_selected = selector.fit_transform(X_train_features, y_train)
X_test_selected = selector.transform(X_test_features)

print(f"Selected features shape - Train: {X_train_selected.shape}, Test: {X_test_selected.shape}")
print(f"Feature reduction: {X_train_features.shape[1]} → {X_train_selected.shape[1]} features")
print(f"Dimensionality reduction: {100 * (1 - X_train_selected.shape[1] / X_train_features.shape[1]):.1f}%\n")

def evaluate_classifier(name, model, X_train, y_train, X_test, y_test):
    """Train and evaluate a classifier."""
    print(f"\nTraining {name}...")
    
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    
    y_pred = model.predict(X_test)
    
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.decision_function(X_test)
    
    accuracy = (y_pred == y_test).mean()
    report = classification_report(y_test, y_pred, output_dict=True)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = auc(recall, precision)
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"  Accuracy: {accuracy:.4f} | Precision: {report['1']['precision']:.4f} | "
          f"Recall: {report['1']['recall']:.4f} | F1: {report['1']['f1-score']:.4f} | "
          f"Time: {train_time:.2f}s")
    
    return {
        'name': name, 'model': model, 'accuracy': accuracy,
        'precision': report['1']['precision'], 'recall': report['1']['recall'],
        'f1': report['1']['f1-score'], 'roc_auc': roc_auc, 'pr_auc': pr_auc,
        'fpr': fpr, 'tpr': tpr, 'precision_curve': precision,
        'recall_curve': recall, 'train_time': train_time, 'confusion_matrix': cm
    }

classifiers = [
    ("Naive Bayes", MultinomialNB(alpha=0.1)),
    ("Logistic Regression", LogisticRegression(C=10, solver='liblinear', max_iter=1000)),
    ("Linear SVM", LinearSVC(C=1.0, max_iter=2000)),
    ("Random Forest", RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42))
]

results = []
for name, model in classifiers:
    result = evaluate_classifier(name, model, X_train_selected, y_train, X_test_selected, y_test)
    results.append(result)
metrics_df = pd.DataFrame([
    {
        'Classifier': r['name'],
        'Accuracy': f"{r['accuracy']:.4f}",
        'Precision': f"{r['precision']:.4f}",
        'Recall': f"{r['recall']:.4f}",
        'F1-Score': f"{r['f1']:.4f}",
        'ROC AUC': f"{r['roc_auc']:.4f}",
        'PR AUC': f"{r['pr_auc']:.4f}",
        'Train Time (s)': f"{r['train_time']:.2f}"
    }
    for r in results
])

print("\n" + metrics_df.to_string(index=False))
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

ax = axes[0, 0]
for r in results:
    ax.plot(r['fpr'], r['tpr'], label=f"{r['name']} (AUC={r['roc_auc']:.3f})")
ax.plot([0, 1], [0, 1], 'k--', label='Random')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves')
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[0, 1]
for r in results:
    ax.plot(r['recall_curve'], r['precision_curve'], label=f"{r['name']} (AUC={r['pr_auc']:.3f})")
ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.set_title('Precision-Recall Curves')
ax.legend()
ax.grid(True, alpha=0.3)
ax = axes[1, 0]
names = [r['name'] for r in results]
accuracies = [r['accuracy'] for r in results]
colors = plt.cm.viridis(np.linspace(0, 1, len(results)))
ax.bar(names, accuracies, color=colors, alpha=0.7)
ax.set_ylabel('Accuracy')
ax.set_title('Classifier Accuracy Comparison')
ax.set_ylim([0, 1])
for i, (name, acc) in enumerate(zip(names, accuracies)):
    ax.text(i, acc + 0.02, f'{acc:.3f}', ha='center', va='bottom')

ax = axes[1, 1]
f1_scores = [r['f1'] for r in results]
ax.bar(names, f1_scores, color=colors, alpha=0.7)
ax.set_ylabel('F1-Score')
ax.set_title('Classifier F1-Score Comparison')
ax.set_ylim([0, 1])
for i, (name, f1) in enumerate(zip(names, f1_scores)):
    ax.text(i, f1 + 0.02, f'{f1:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.savefig('classification_results.png', dpi=300, bbox_inches='tight')
plt.show()
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for i, r in enumerate(results):
    sns.heatmap(r['confusion_matrix'], annot=True, fmt='d', cmap='Blues', ax=axes[i])
    axes[i].set_title(f"Confusion Matrix: {r['name']}")
    axes[i].set_xlabel('Predicted')
    axes[i].set_ylabel('Actual')
    axes[i].set_xticklabels(['Ham', 'Spam'])
    axes[i].set_yticklabels(['Ham', 'Spam'])

plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.show()

best_result = max(results, key=lambda x: x['f1'])
print(f"\n{'Best Model:':<25} {best_result['name']}")
print(f"{'F1-Score:':<25} {best_result['f1']:.4f}")
print(f"{'Accuracy:':<25} {best_result['accuracy']:.4f}")
print(f"{'Precision:':<25} {best_result['precision']:.4f}")
print(f"{'Recall:':<25} {best_result['recall']:.4f}")



