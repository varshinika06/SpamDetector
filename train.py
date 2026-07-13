import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from preprocess import clean_text

df = pd.read_csv("../dataset/spam.csv")
df["cleaned"] = df["message"].apply(clean_text)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["cleaned"])
y = df["label"]

model = MultinomialNB()
model.fit(X, y)

joblib.dump(model, "../model.pkl")
joblib.dump(vectorizer, "../vectorizer.pkl")

print("Model trained and saved!")