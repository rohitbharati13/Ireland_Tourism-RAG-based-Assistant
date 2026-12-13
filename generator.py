import torch
from transformers import pipeline
from nltk.tokenize import sent_tokenize
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from config import LLM_MODEL

# ── Load LLM ──────────────────────────────────────────────────────
def load_generator():
    device = 0 if torch.cuda.is_available() else -1
    dtype  = torch.float16 if torch.cuda.is_available() else torch.float32

    print(f"⏳ Loading LLM: {LLM_MODEL}...")
    gen = pipeline(
        "text-generation",
        model=LLM_MODEL,
        tokenizer=LLM_MODEL,
        device=device,
        torch_dtype=dtype
    )
    print("✅ LLM loaded!")
    return gen

# ── Build prompt ──────────────────────────────────────────────────
def build_prompt(query, retrieved_docs):
    # Join retrieved chunks into one context block
    context = ""
    for i, doc in enumerate(retrieved_docs, start=1):
        context += f"[{i}] Section: {doc['section']}\n{doc['text']}\n\n"

    prompt = f"""You are an Ireland tourism assistant.
Answer using ONLY the context below.
If the answer is not in the context, say: Not available in the context.

Question: {query}

Context:
{context}
Answer:"""

    return prompt

# ── Generate answer ───────────────────────────────────────────────
def generate_answer(query, retrieved_docs, generator):
    prompt = build_prompt(query, retrieved_docs)
    output = generator(
        prompt,
        max_new_tokens=150,
        do_sample=False,
        return_full_text=False
    )
    answer = output[0]["generated_text"].strip()
    return answer or "Not available in the context."

# ── Detect hallucinations ─────────────────────────────────────────
# WHY: checks if the answer is actually supported by retrieved chunks
# If a sentence in the answer doesn't match any chunk → hallucination

def detect_hallucinations(answer, retrieved_docs, embed_model):
    sentences = [s.strip() for s in sent_tokenize(answer) if s.strip()]

    # If answer is a fallback phrase, no hallucination
    if not sentences or sentences[0] == "Not available in the context.":
        return 0.0, []

    # Embed answer sentences and chunk texts
    chunk_texts  = [d["text"] for d in retrieved_docs]
    chunk_embs   = embed_model.encode(chunk_texts, convert_to_numpy=True, normalize_embeddings=True)
    answer_embs  = embed_model.encode(sentences,   convert_to_numpy=True, normalize_embeddings=True)

    hallucinated = []
    for sentence, emb in zip(sentences, answer_embs):
        # Check similarity of this sentence against all chunks
        sims = cosine_similarity([emb], chunk_embs)[0]
        if max(sims) < 0.60:   # below 60% similarity = hallucination
            hallucinated.append(sentence)

    rate = len(hallucinated) / len(sentences)
    return rate, hallucinated


# ── Test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    from chunks import build_all_chunks
    from embedder import load_embed_model, build_embeddings, build_faiss_index, build_bm25_index
    from retriever import hybrid_search, load_reranker, rerank

    chunks_df         = build_all_chunks()
    embed_model       = load_embed_model()
    embeddings, texts = build_embeddings(embed_model, chunks_df)
    faiss_index       = build_faiss_index(embeddings)
    bm25_index        = build_bm25_index(texts)
    reranker          = load_reranker()
    generator         = load_generator()

    query    = "What are things to do in Galway?"
    results  = hybrid_search(query, embed_model, faiss_index, bm25_index, chunks_df)
    results  = rerank(query, results, reranker)
    answer   = generate_answer(query, results, generator)
    rate, _  = detect_hallucinations(answer, results, embed_model)

    print("\n📍 Query:", query)
    print("💡 Answer:", answer)
    print("🛡️ Hallucination rate:", rate)