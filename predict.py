import pickle
from preprocess import transform_text


def load_artifacts(model_path='../models/model.pkl', tfidf_path='../models/vectorizer.pkl'):
    """Load saved model and vectorizer."""
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(tfidf_path, 'rb') as f:
        tfidf = pickle.load(f)
    return model, tfidf


def predict(text, model, tfidf):
    """
    Predict whether a given message is spam or not.
    Returns: 'Spam' or 'Not Spam'
    """
    transformed = transform_text(text)
    vector = tfidf.transform([transformed]).toarray()
    result = model.predict(vector)[0]
    return "Spam" if result == 1 else "Not Spam"
