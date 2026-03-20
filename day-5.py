# ============================================
# Content-Based Movie Recommender System
# TF-IDF + Sentence-BERT + FAISS
# ============================================

import pandas as pd
import numpy as np

# NLP
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sentence-BERT
from sentence_transformers import SentenceTransformer

# FAISS
import faiss

# --------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------
df = pd.read_csv("movies.csv")   # change if needed
df.fillna("", inplace=True)

print("Dataset Loaded:", df.shape)

# --------------------------------------------
# 2. COMBINE FEATURES
# --------------------------------------------
def combine_features(row):
    return f"{row['title']} {row['genres']} {row['overview']} {row['cast']}"

df["combined"] = df.apply(combine_features, axis=1)

# --------------------------------------------
# 3. TF-IDF MODEL
# --------------------------------------------
print("\nBuilding TF-IDF...")

tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(df["combined"])

cosine_sim = cosine_similarity(tfidf_matrix)

print("TF-IDF Done!")

# --------------------------------------------
# 4. SENTENCE-BERT EMBEDDINGS
# --------------------------------------------
print("\nLoading Sentence-BERT model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Generating embeddings...")

embeddings = model.encode(
    df["combined"].tolist(),
    show_progress_bar=True
)

embeddings = np.array(embeddings).astype("float32")

print("Embeddings shape:", embeddings.shape)

# --------------------------------------------
# 5. FAISS INDEX
# --------------------------------------------
print("\nBuilding FAISS index...")

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

print("FAISS index ready!")

# --------------------------------------------
# 6. RECOMMENDATION FUNCTIONS
# --------------------------------------------

# TF-IDF Recommendation
def recommend_tfidf(movie_title, top_k=5):
    if movie_title not in df["title"].values:
        return ["Movie not found"]

    idx = df[df["title"] == movie_title].index[0]

    scores = list(enumerate(cosine_sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    results = []
    for i in scores[1:top_k+1]:
        results.append(df.iloc[i[0]]["title"])

    return results


# BERT + FAISS Recommendation
def recommend_bert(movie_title, top_k=5):
    if movie_title not in df["title"].values:
        return ["Movie not found"]

    idx = df[df["title"] == movie_title].index[0]
    query_vector = embeddings[idx].reshape(1, -1)

    distances, indices = index.search(query_vector, top_k + 1)

    results = []
    for i in indices[0]:
        if i != idx:
            results.append(df.iloc[i]["title"])

    return results[:top_k]


# --------------------------------------------
# 7. INTERACTIVE TEST
# --------------------------------------------
while True:
    print("\n==============================")
    movie = input("Enter movie name (or 'exit'): ")

    if movie.lower() == "exit":
        break

    print("\n🎬 TF-IDF Recommendations:")
    print(recommend_tfidf(movie))

    print("\n🤖 BERT + FAISS Recommendations:")
    print(recommend_bert(movie))