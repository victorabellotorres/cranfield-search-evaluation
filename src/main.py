import os
import numpy as np
from pathlib import Path
import pickle
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "cranfield"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
REPR_DIR = BASE_DIR / "representations"
REPR_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. Data Loading

print("=" * 70)
print("1. DATA LOADING")
print("=" * 70)

# Load documents (1..1400)
n_docs = 1400
documents = []
for i in range(1, n_docs + 1):
    with open(DATA_DIR / "d" / f"{i}.txt") as f:
        documents.append(f.read().strip())

# Load queries (1..225)
n_queries = 225
queries = []
for i in range(1, n_queries + 1):
    with open(DATA_DIR / "q" / f"{i}.txt") as f:
        queries.append(f.read().strip())

# Load relevance, each file contains the IDs of relevant docs for that query
relevance = {}
for qid in range(1, n_queries + 1):
    with open(DATA_DIR / "r" / f"{qid}.txt") as f:
        relevance[qid] = set(int(line) for line in f)

print(f"Documents loaded: {len(documents)}")
print(f"Queries loaded:   {len(queries)}")
print(f"Relevance judgments: {len(relevance)}")
print(f"Avg relevant docs per query: {np.mean([len(v) for v in relevance.values()]):.1f}")
print(f"\nSample query (q1): {queries[0][:100]}...")
print(f"Relevant docs for q1: {sorted(list(relevance[1]))[:10]}... ({len(relevance[1])} total)")

# ============================================================
# 2. Sparse Representations

print("\n" + "=" * 70)
print("2. SPARSE REPRESENTATIONS")
print("=" * 70)

# We build the full corpus (docs + queries) together so they share the same vocabulary.
# Documents come first (indices 0..1399), queries after (indices 1400..1400+n_queries-1).
corpus = documents + queries

# Binary representation
print("Building Binary representation...")
binary_vectorizer = CountVectorizer(binary=True)
binary_matrix = binary_vectorizer.fit_transform(corpus)
print(f"  Vocabulary size: {len(binary_vectorizer.vocabulary_)}")
print(f"  Matrix shape: {binary_matrix.shape}")

# Term Frequency representation
print("Building Term Frequency representation...")
tf_vectorizer = CountVectorizer()
tf_matrix = tf_vectorizer.fit_transform(corpus)
print(f"  Vocabulary size: {len(tf_vectorizer.vocabulary_)}")
print(f"  Matrix shape: {tf_matrix.shape}")

# TF-IDF representation
print("Building TF-IDF representation...")
tfidf_vectorizer = TfidfVectorizer()
tfidf_matrix = tfidf_vectorizer.fit_transform(corpus)
print(f"  Vocabulary size: {len(tfidf_vectorizer.vocabulary_)}")
print(f"  Matrix shape: {tfidf_matrix.shape}")

# BM25 representation
print("Building BM25 representation...")
from rank_bm25 import BM25Okapi
tokenized_docs = [doc.lower().split() for doc in documents]
bm25 = BM25Okapi(tokenized_docs)
print(f"  Corpus size (BM25): {len(tokenized_docs)} documents")

# ============================================================
# 3. Dense Representation (Sentence Transformers)

print("\n" + "=" * 70)
print("3. DENSE REPRESENTATION (Sentence Transformers)")
print("=" * 70)

from sentence_transformers import SentenceTransformer

model_name = "nomic-ai/nomic-embed-text-v1.5"
print(f"Loading model: {model_name}...")
st_model = SentenceTransformer(model_name)

print("Encoding documents (this may take a minute)...")
doc_embeddings = st_model.encode(documents, show_progress_bar=True, batch_size=64)
print("Encoding queries...")
query_embeddings = st_model.encode(queries, show_progress_bar=True, batch_size=64)

print(f"  Document embeddings shape: {doc_embeddings.shape}")
print(f"  Query embeddings shape: {query_embeddings.shape}")


# 3.2 Dense Representation but adding recommended prefix to the documents and queries (you can found the recommended prefix in the hugging face page of the model: https://huggingface.co/nomic-ai/nomic-embed-text-v1.5)

print("Encoding documents with prefix...")
doc_embeddings_prefix = st_model.encode(["query: " + doc for doc in documents], show_progress_bar=True, batch_size=64)
print("Encoding queries with prefix...")
query_embeddings_prefix = st_model.encode(["query: " + query for query in queries], show_progress_bar=True, batch_size=64)

print(f"  Document embeddings shape: {doc_embeddings_prefix.shape}")
print(f"  Query embeddings shape: {query_embeddings_prefix.shape}")


# ============================================================
# 4. Save Representations

# npz is a SciPy specific format for saving sparse matrices. 
# pickle (.pkl) is a Python specific format for saving Python objects.
# numpy (.npy) is a NumPy specific format for saving NumPy arrays.

print("\n" + "=" * 70)
print("4. SAVE REPRESENTATIONS")
print("=" * 70)

print("Saving Sparse Representations...")
sp.save_npz(REPR_DIR / "binary_matrix.npz", binary_matrix)
sp.save_npz(REPR_DIR / "tf_matrix.npz", tf_matrix)
sp.save_npz(REPR_DIR / "tfidf_matrix.npz", tfidf_matrix)

print("Saving BM25...")
with open(REPR_DIR / "bm25.pkl", "wb") as f:
    pickle.dump(bm25, f)

print("Saving Dense Representations...")
np.save(REPR_DIR / "doc_embeddings.npy", doc_embeddings)
np.save(REPR_DIR / "query_embeddings.npy", query_embeddings)
np.save(REPR_DIR / "doc_embeddings_prefix.npy", doc_embeddings_prefix)
np.save(REPR_DIR / "query_embeddings_prefix.npy", query_embeddings_prefix)

print(f"\nAll representations saved successfully in: {REPR_DIR}")
