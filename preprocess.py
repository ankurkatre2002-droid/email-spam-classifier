import nltk
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

ps = PorterStemmer()

def transform_text(text):
    """
    Clean and preprocess raw text:
    - Lowercase
    - Tokenize
    - Remove special characters
    - Remove stopwords and punctuation
    - Apply stemming
    """
    text = text.lower()
    text = nltk.word_tokenize(text)

    # Keep only alphanumeric tokens
    tokens = [word for word in text if word.isalnum()]

    # Remove stopwords and punctuation
    tokens = [
        word for word in tokens
        if word not in stopwords.words('english')
        and word not in string.punctuation
    ]

    # Apply stemming
    tokens = [ps.stem(word) for word in tokens]

    return " ".join(tokens)
