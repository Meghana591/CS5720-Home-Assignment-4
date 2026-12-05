
import nltk
import string
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download required NLTK resources
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")

# Input sentence
sentence = "NLP techniques are used in virtual assistants like Alexa and Siri."

# Create tokenizer, stopwords list, and stemmer
tokens = word_tokenize(sentence)
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

# Step 1: Original tokens
print("Original Tokens:")
print(tokens)

# Step 2: Remove stopwords and punctuation
filtered_tokens = [
    word for word in tokens
    if word.lower() not in stop_words
    and word not in string.punctuation
]

print("\nTokens Without Stopwords:")
print(filtered_tokens)

# Step 3: Apply stemming
stemmed_words = [stemmer.stem(word) for word in filtered_tokens]

print("\nStemmed Words:")
print(stemmed_words)
