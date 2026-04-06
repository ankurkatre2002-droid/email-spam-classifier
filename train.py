import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, confusion_matrix
from preprocess import transform_text


def load_data(filepath):
    """Load and clean the spam dataset."""
    df = pd.read_csv(filepath, encoding='latin-1')

    # Drop unnamed columns
    df = df[['v1', 'v2']]
    df.rename(columns={'v1': 'target', 'v2': 'text'}, inplace=True)

    # Encode labels: ham=0, spam=1
    df['target'] = df['target'].map({'ham': 0, 'spam': 1})

    # Remove duplicates
    df = df.drop_duplicates(keep='first').reset_index(drop=True)

    return df


def train_model(df):
    """Preprocess, vectorize, and train the spam classifier."""
    print("Preprocessing text...")
    df['transformed_text'] = df['text'].apply(transform_text)

    # TF-IDF vectorization
    tfidf = TfidfVectorizer(max_features=3000)
    X = tfidf.fit_transform(df['transformed_text']).toarray()
    y = df['target'].values

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=2
    )

    # Train Multinomial Naive Bayes (best precision on this dataset)
    model = MultinomialNB()
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision : {precision_score(y_test, y_pred):.4f}")
    print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

    return model, tfidf


def save_artifacts(model, tfidf, model_path='../models/model.pkl', tfidf_path='../models/vectorizer.pkl'):
    """Save trained model and vectorizer to disk."""
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    with open(tfidf_path, 'wb') as f:
        pickle.dump(tfidf, f)
    print(f"Model saved to {model_path}")
    print(f"Vectorizer saved to {tfidf_path}")


if __name__ == '__main__':
    df = load_data('../data/spam.csv')
    model, tfidf = train_model(df)
    save_artifacts(model, tfidf)
