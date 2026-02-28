"""
SentimentScope - Training with Sentiment140 Dataset
"""

import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

def load_dataset():

    print("Loading Sentiment140 dataset...")

    df = pd.read_csv(
        "sentiment140.csv",
        encoding="latin-1",
        header=None
    )

    # Dataset structure:
    # 0 = sentiment
    # 5 = text
    df = df[[0, 5]]
    df.columns = ["sentiment", "text"]

    # Map labels
    df["sentiment"] = df["sentiment"].map({
        0: "negative",
        4: "positive"
    })

    # Drop any missing values
    df = df.dropna()

    # Sample 50,000 rows for faster training
    df = df.sample(50000, random_state=42)

    print("Dataset loaded:", df["sentiment"].value_counts().to_dict())

    return df


def main():

    print("Training SentimentScope with real dataset...")

    df = load_dataset()

    X = df["text"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000
    )

    print("Vectorizing text...")
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("Training Logistic Regression...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)

    print("\nAccuracy:", f"{accuracy:.2%}")
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))

    # Save model
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    with open("model_metadata.pkl", "wb") as f:
        pickle.dump({"accuracy": accuracy}, f)

    print("\nModel saved successfully!")


if __name__ == "__main__":
    main()