import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

print("Loading dataset...")

data = pd.read_csv("dataset.csv")

X = data["text"]
y = data["sentiment"]

print("Creating vectors...")

vectorizer = TfidfVectorizer()
X_vector = vectorizer.fit_transform(X)

print("Training model...")

model = LogisticRegression(max_iter=1000)
model.fit(X_vector, y)

print("Saving files...")

joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Training completed successfully!")