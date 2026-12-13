# embedder.py

import numpy as np
import faiss
import nltk
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL

nltk.download("stopwords", quiet=True)

# ── Load embedding model ──────────────────────────────────────────
def load_embed_model():
    print("⏳ Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    print("✅ Embedding model loaded!")
    return model

# ── Convert chunks to embeddings ─────────────────────────────────
def build_embeddings(embed_model, chunks_df):
    # Add source + section info to each chunk text before embedding
    # WHY: gives the model more context about what type of chunk it is
    texts = chunks_df.apply(
        lambda r: f"Source: {r['source']}. Section: {r['section']}. {r['text']}",
        axis=1
    ).tolist()

    print(f"⏳ Encoding {len(texts)} chunks...")
    embeddings = embed_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )
    print("✅ Embeddings built! Shape:", embeddings.shape)
    return embeddings, texts

# ── Build FAISS index ─────────────────────────────────────────────
def build_faiss_index(embeddings):
    # WHY FAISS: it does super fast similarity search on large vectors
    vectors = embeddings.astype("float32").copy()
    faiss.normalize_L2(vectors)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    print(f"✅ FAISS index built! Total vectors: {index.ntotal}")
    return index

# ── Build BM25 index ──────────────────────────────────────────────
# WHY BM25: keyword-based search. Good for specific words like place names.
# FAISS is good for meaning. BM25 is good for exact words.
# We use BOTH together = hybrid search.

stop_words = set(stopwords.words("english"))
stemmer    = PorterStemmer()

def tokenize(text):
    text   = str(text).lower()
    tokens = re.findall(r"\b[a-zA-Z]+\b", text)
    tokens = [stemmer.stem(t) for t in tokens if t not in stop_words]
    return tokens

def build_bm25_index(texts):
    tokenized = [tokenize(t) for t in texts]
    bm25      = BM25Okapi(tokenized)
    print("✅ BM25 index built!")
    return bm25


# ── Test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    from chunks import build_all_chunks

    chunks_df         = build_all_chunks()
    embed_model       = load_embed_model()
    embeddings, texts = build_embeddings(embed_model, chunks_df)
    faiss_index       = build_faiss_index(embeddings)
    bm25_index        = build_bm25_index(texts)