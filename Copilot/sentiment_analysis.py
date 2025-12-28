# import pandas as pd
# import numpy as np
# import nltk
# from sklearn.model_selection import train_test_split
# from sklearn.feature_extraction.text import CountVectorizer
# from sklearn.naive_bayes import MultinomialNB
# from sklearn.metrics import accuracy_score, classification_report

# # Download NLTK data
# nltk.download('punkt_tab')
# nltk.download('stopwords')

# def preprocess_text(text):
#     # Tokenize text
#     tokens = nltk.word_tokenize(text)
#     # Remove stopwords
#     stopwords = nltk.corpus.stopwords.words('english')
#     tokens = [word for word in tokens if word.lower() not in stopwords]
#     # Join tokens back into a single string
#     return ' '.join(tokens)

# # Load dataset
# data = pd.read_csv('sentiment_dataset.csv')

# # Preprocess text data
# data['text'] = data['text'].apply(preprocess_text)

# # Split dataset into training and testing sets
# X_train, X_test, y_train, y_test = train_test_split(data['text'], data['label'], test_size=0.2, random_state=42)

# # Vectorize text data
# vectorizer = CountVectorizer()
# X_train_vec = vectorizer.fit_transform(X_train)
# X_test_vec = vectorizer.transform(X_test)

# # Train a Naive Bayes classifier
# model = MultinomialNB()
# model.fit(X_train_vec, y_train)

# # Make predictions on the test set
# y_pred = model.predict(X_test_vec)

# # Evaluate the model
# accuracy = accuracy_score(y_test, y_pred)
# report = classification_report(y_test, y_pred)

# print(f'Accuracy: {accuracy}')
# print('Classification Report:')
# print(report)
import pandas as pd
import os
import nltk
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib

# =========================
# Load dataset
# =========================
data_path = 'sentiment_dataset.csv'
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Dataset file not found: {data_path}")

data = pd.read_csv(data_path)
if 'text' not in data.columns or 'label' not in data.columns:
    raise KeyError("Dataset must contain 'text' and 'label' columns")

# =========================
# Drop missing values
# =========================
data = data.dropna(subset=['text', 'label'])

# =========================
# Encode labels
# =========================
le = LabelEncoder()
data['label'] = le.fit_transform(data['label'])

# =========================
# Download NLTK resources
# =========================
NLTK_DATA_DIR = r'C:\nltk_data'  # Change if needed
os.makedirs(NLTK_DATA_DIR, exist_ok=True)
nltk.data.path.append(NLTK_DATA_DIR)

def download_nltk_resource(resource_path, resource_name):
    try:
        nltk.data.find(resource_path)
    except LookupError:
        nltk.download(resource_name, download_dir=NLTK_DATA_DIR)

download_nltk_resource('tokenizers/punkt', 'punkt')
download_nltk_resource('corpora/stopwords', 'stopwords')

# =========================
# Preprocess text
# =========================
def preprocess_text(text):
    tokens = nltk.word_tokenize(str(text))
    stopwords = set(nltk.corpus.stopwords.words('english'))
    tokens = [word for word in tokens if word.lower() not in stopwords]
    return ' '.join(tokens)

data['text'] = data['text'].apply(preprocess_text)

# =========================
# Split dataset
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    data['text'], data['label'], test_size=0.2, random_state=42
)

# =========================
# Vectorize text
# =========================
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# =========================
# Train model
# =========================
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# =========================
# Evaluate
# =========================
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)
print(f'Accuracy: {accuracy:.4f}')
print('Classification Report:')
print(report)

# =========================
# Save model and vectorizer
# =========================
joblib.dump(model, 'model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')
print("Model and vectorizer saved successfully.")
