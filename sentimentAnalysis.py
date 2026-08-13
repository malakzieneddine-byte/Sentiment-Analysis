# Import necessary libraries
import nltk 
from nltk.corpus import movie_reviews
from nltk.classify import NaiveBayesClassifier
from nltk.classify.util import accuracy as nltk_accuracy
from nltk.corpus import stopwords
import random

# Download the NLTK data files
nltk.download('movie_reviews')
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')

# Preprocess the dataset and extract features
def extract_features(words):
    return {word: True for word in words}

# Load the movie reviews dataset from NLTK
documents = [(list(movie_reviews.words(fileid)), category)
             for category in movie_reviews.categories()
             for fileid in movie_reviews.fileids(category)]

# Shuffle the documents to ensure randomness
random.shuffle(documents)

# Prepare the dataset for training and testing
featuresets = [(extract_features(d), c) for (d, c) in documents]
train_set, test_set = featuresets[:1600], featuresets[1600:]

# Train the Naive Bayes Classifier
classifier = NaiveBayesClassifier.train(train_set)

# Evaluate the model using accuracy
accuracy = nltk_accuracy(classifier, test_set)
print(f'Accuracy: {accuracy*100:.2f}%')

# Show the most informative features
classifier.show_most_informative_features(10)

# Test on new input sentences
def analyze_sentiment(text):
    # Tokenize the input text and remove stop words
    words = nltk.word_tokenize(text)
    words = [word for word in words if word not in stopwords.words('english')]
    
    # Predict the sentiment of the input text
    features = extract_features(words)
    return classifier.classify(features)

# Test the classifier on new sentences
test_sentences = [
    "I loved this movie! It was fantastic and thrilling.",
    "This film was terrible. I hated every moment of it.",
    "The plot was mediocre, but the acting was great.",
    "An absolute masterpiece! Highly recommend it.",
    "Not worth watching. It was a waste of time."
]
for sentence in test_sentences:
    print(f'Sentence: {sentence} ')
    print(f'Sentiment: {analyze_sentiment(sentence)}')
    print()