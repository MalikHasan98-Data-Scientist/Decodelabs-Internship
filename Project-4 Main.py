"""
This project analyzes product reviews using Natural Language Processing
to classify sentiment as Positive, Negative, or Neutral.
"""

import pandas as pd
import numpy as np
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import warnings
import matplotlib.pyplot as plt
import seaborn as sns

# Download required NLTK data
print("Downloading required NLTK data...")
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)  # This is the missing one
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

warnings.filterwarnings('ignore')

# ============================================================================
# STEP 1: Load and Explore the Dataset
# ============================================================================

print("\n" + "="*70)
print("STEP 1: Loading Dataset...")
print("="*70)

# Load the dataset with reviews
df = pd.read_csv('Dataset_with_Reviews.csv')

print(f"\nDataset Shape: {df.shape}")
print(f"\nColumns: {list(df.columns)}")
print(f"\nSentiment Distribution:")
print(df['Sentiment'].value_counts())

# Quick stats
print(f"\nAverage Rating: {df['Rating'].mean():.2f}")
print(f"Rating Range: {df['Rating'].min()} - {df['Rating'].max()}")

# ============================================================================
# STEP 2: Text Preprocessing
# ============================================================================

print("\n" + "="*70)
print("STEP 2: Text Preprocessing...")
print("="*70)

class TextPreprocessor:
    """
    A class to handle text preprocessing for NLP tasks.
    Includes tokenization, stopword removal, and lemmatization.
    """
    
    def __init__(self):
        """Initialize the preprocessor with NLTK tools"""
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
    def clean_text(self, text):
        """
        Clean and preprocess a single text document.
        
        Steps:
        1. Convert to lowercase
        2. Remove punctuation and special characters
        3. Remove numbers
        4. Tokenize
        5. Remove stopwords
        6. Lemmatize
        """
        # Make sure text is a string
        if not isinstance(text, str):
            text = str(text)
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation and special characters
        text = re.sub(r'[^\w\s]', '', text)
        
        # Remove numbers (optional - depends on use case)
        text = re.sub(r'\d+', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        processed_tokens = []
        for token in tokens:
            if token not in self.stop_words and len(token) > 2:
                lemma = self.lemmatizer.lemmatize(token)
                processed_tokens.append(lemma)
        
        # Join back to string
        processed_text = ' '.join(processed_tokens)
        
        return processed_text
    
    def preprocess_series(self, text_series):
        """Apply preprocessing to a pandas Series"""
        print("Preprocessing text data...")
        return text_series.apply(self.clean_text)

# Initialize preprocessor
preprocessor = TextPreprocessor()

# Show example before and after preprocessing
print("\nExample of preprocessing:")
print("-" * 70)
original_text = df['Review'].iloc[0]
processed_text = preprocessor.clean_text(original_text)
print(f"Original:  {original_text}")
print(f"Processed: {processed_text}")

# Apply preprocessing to all reviews
df['Processed_Review'] = preprocessor.preprocess_series(df['Review'])

# ============================================================================
# STEP 3: Prepare Training and Test Data
# ============================================================================

print("\n" + "="*70)
print("STEP 3: Preparing Training and Test Data...")
print("="*70)

# For this project, we'll focus on binary classification (Positive vs Negative)
# Filter out Neutral reviews for binary classification
df_binary = df[df['Sentiment'] != 'Neutral'].copy()

print(f"\nRecords for binary classification: {len(df_binary)}")
print(f"Positive: {len(df_binary[df_binary['Sentiment'] == 'Positive'])}")
print(f"Negative: {len(df_binary[df_binary['Sentiment'] == 'Negative'])}")

# Split the data
X = df_binary['Processed_Review']
y = df_binary['Sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42,
    stratify=y  # Maintain same distribution in train and test
)

print(f"\nTraining set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")

# ============================================================================
# STEP 4: Feature Extraction using TF-IDF
# ============================================================================

print("\n" + "="*70)
print("STEP 4: Converting Text to Features (TF-IDF)...")
print("="*70)

# Create TF-IDF Vectorizer
tfidf_vectorizer = TfidfVectorizer(
    max_features=1000,        # Only keep top 1000 features
    ngram_range=(1, 2),       # Use unigrams and bigrams
    min_df=2,                 # Ignore terms that appear in less than 2 documents
    max_df=0.8,               # Ignore terms that appear in more than 80% of documents
    sublinear_tf=True         # Apply sublinear tf scaling
)

# Fit and transform training data
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)

# Transform test data
X_test_tfidf = tfidf_vectorizer.transform(X_test)

print(f"\nTF-IDF Matrix Shape (Training): {X_train_tfidf.shape}")
print(f"Number of features: {len(tfidf_vectorizer.get_feature_names_out())}")

# Show some feature names
feature_names = tfidf_vectorizer.get_feature_names_out()
print(f"\nSample features: {feature_names[:10]}")

# ============================================================================
# STEP 5: Train Naive Bayes Classifier
# ============================================================================

print("\n" + "="*70)
print("STEP 5: Training Naive Bayes Classifier...")
print("="*70)

# Initialize and train Naive Bayes
nb_classifier = MultinomialNB(alpha=0.1)  # Smoothing parameter
nb_classifier.fit(X_train_tfidf, y_train)

print("Naive Bayes model trained successfully!")

# Make predictions
nb_predictions = nb_classifier.predict(X_test_tfidf)

# Evaluate the model
print("\nNaive Bayes Performance:")
print("-" * 70)
print(f"Accuracy: {accuracy_score(y_test, nb_predictions):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, nb_predictions))

# Confusion Matrix
cm_nb = confusion_matrix(y_test, nb_predictions)
print("\nConfusion Matrix:")
print(cm_nb)

# ============================================================================
# STEP 6: Train SVM Classifier
# ============================================================================

print("\n" + "="*70)
print("STEP 6: Training SVM Classifier...")
print("="*70)

# Initialize and train SVM
svm_classifier = LinearSVC(
    C=1.0,
    class_weight='balanced',
    random_state=42,
    max_iter=10000
)
svm_classifier.fit(X_train_tfidf, y_train)

print("SVM model trained successfully!")

# Make predictions
svm_predictions = svm_classifier.predict(X_test_tfidf)

# Evaluate the model
print("\nSVM Performance:")
print("-" * 70)
print(f"Accuracy: {accuracy_score(y_test, svm_predictions):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, svm_predictions))

# Confusion Matrix
cm_svm = confusion_matrix(y_test, svm_predictions)
print("\nConfusion Matrix:")
print(cm_svm)

# ============================================================================
# STEP 7: Compare Models
# ============================================================================

print("\n" + "="*70)
print("STEP 7: Model Comparison")
print("="*70)

nb_accuracy = accuracy_score(y_test, nb_predictions)
svm_accuracy = accuracy_score(y_test, svm_predictions)

print(f"\n{'Model':<20} {'Accuracy':<15}")
print("-" * 35)
print(f"{'Naive Bayes':<20} {nb_accuracy:<15.4f}")
print(f"{'SVM':<20} {svm_accuracy:<15.4f}")

# Determine best model
if svm_accuracy > nb_accuracy:
    best_model = svm_classifier
    best_model_name = "SVM"
    best_accuracy = svm_accuracy
else:
    best_model = nb_classifier
    best_model_name = "Naive Bayes"
    best_accuracy = nb_accuracy

print(f"\nBest Model: {best_model_name} with accuracy {best_accuracy:.4f}")

# ============================================================================
# STEP 8: Predict on New Reviews
# ============================================================================

print("\n" + "="*70)
print("STEP 8: Testing on New Reviews")
print("="*70)

# Some new reviews to test
new_reviews = [
    "This product is absolutely amazing! Best purchase ever!",
    "Terrible quality. Broke after one day. Very disappointed.",
    "Great value for money. Works perfectly and looks great.",
    "Waste of money. Does not work as advertised.",
    "Excellent customer service and fast shipping. Love it!",
    "Poor quality. Would not recommend to anyone."
]

print("\nPredicting sentiment for new reviews:")
print("-" * 70)

for i, review in enumerate(new_reviews, 1):
    # Preprocess the review
    processed_review = preprocessor.clean_text(review)
    
    # Convert to TF-IDF features
    review_tfidf = tfidf_vectorizer.transform([processed_review])
    
    # Predict
    prediction = best_model.predict(review_tfidf)[0]
    
    # Get confidence if possible
    if hasattr(best_model, 'predict_proba'):
        confidence = max(best_model.predict_proba(review_tfidf)[0]) * 100
    else:
        confidence = "N/A"
    
    print(f"\nReview {i}: {review}")
    print(f"Predicted Sentiment: {prediction}")
    print(f"Confidence: {confidence}")

# ============================================================================
# STEP 9: Analyze Important Features
# ============================================================================

print("\n" + "="*70)
print("STEP 9: Important Features Analysis")
print("="*70)

# Get feature names
feature_names = tfidf_vectorizer.get_feature_names_out()

# For Naive Bayes, we can look at feature probabilities
if best_model_name == "Naive Bayes":
    # Get the probability for positive class
    pos_probs = np.exp(best_model.feature_log_prob_[1])  # Index 1 is usually Positive
    
    # Get top 10 features for positive sentiment
    top_positive_idx = np.argsort(pos_probs)[-10:][::-1]
    
    print("\nTop 10 words associated with Positive sentiment:")
    print("-" * 70)
    for idx in top_positive_idx:
        print(f"  {feature_names[idx]:<20} {pos_probs[idx]:.4f}")

# ============================================================================
# STEP 10: Saving Results
# ============================================================================

print("\n" + "="*70)
print("STEP 10: Saving Results")
print("="*70)

# Get predictions for test set
test_predictions = best_model.predict(X_test_tfidf)

# Reset indices to align properly
X_test_reset = X_test.reset_index(drop=True)
y_test_reset = y_test.reset_index(drop=True)

# Create results dataframe with test set only
results_df = pd.DataFrame({
    'Review': X_test_reset,
    'Actual_Sentiment': y_test_reset,
    'Predicted_Sentiment': test_predictions
})

# Save test set results to CSV
results_df.to_csv('Sentiment_Analysis_Results.csv', index=False)

print("\n✓ Test set results saved to 'Sentiment_Analysis_Results.csv'")
print(f"  Total predictions saved: {len(results_df)}")

# Optional: Generate predictions for ALL reviews in the dataset
print("\n✓ Generating predictions for all reviews...")
all_processed_reviews = df_binary['Processed_Review']
all_tfidf = tfidf_vectorizer.transform(all_processed_reviews)
all_predictions = best_model.predict(all_tfidf)

# Create full results dataframe
df_binary_with_predictions = df_binary.copy()
df_binary_with_predictions['Predicted_Sentiment'] = all_predictions

# Save full dataset with predictions
df_binary_with_predictions.to_csv('All_Reviews_With_Predictions.csv', index=False)

print(f"✓ Full dataset with predictions saved: {len(df_binary_with_predictions)} reviews")
print(f"  File: 'All_Reviews_With_Predictions.csv'")

# Show sample of predictions
print("\n" + "="*70)
print("SAMPLE PREDICTIONS (First 5 reviews):")
print("="*70)
for i in range(min(5, len(results_df))):
    print(f"\nReview {i+1}:")
    print(f"Text: {results_df['Review'].iloc[i][:100]}...")
    print(f"Actual: {results_df['Actual_Sentiment'].iloc[i]}")
    print(f"Predicted: {results_df['Predicted_Sentiment'].iloc[i]}")

# ============================================================================
# Final Summary
# ============================================================================

print("\n" + "="*70)
print("PROJECT COMPLETED SUCCESSFULLY!")
print("="*70)

print(f"""
Summary:
--------
Total Reviews Analyzed: {len(df)}
Binary Classification Records: {len(df_binary)}
Best Model: {best_model_name}
Best Accuracy: {best_accuracy:.4f}

Key Skills Demonstrated:
-----------------------
✓ Text Preprocessing (Tokenization, Stop-word removal, Lemmatization)
✓ TF-IDF Feature Extraction
✓ Naive Bayes Classification
✓ SVM Classification
✓ Model Evaluation and Comparison
✓ Sentiment Prediction on New Data
""")

print("="*70)
