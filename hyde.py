def generate_hyde_doc(query, generator):
    """
    Step 1: Ask LLM to write a fake answer to the question
    Step 2: We will search using that fake answer instead of the raw question
    """

    prompt = f"""You are an Ireland travel guide writer.
Write a short 2-3 sentence passage that answers this question.
Write it like a travel guide — factual and specific.

Question: {query}

Passage:"""

    output = generator(
        prompt,
        max_new_tokens=80,
        do_sample=False,
        return_full_text=False
    )

    hyde_doc = output[0]["generated_text"].strip()

    # If model returns nothing useful, fall back to original question
    if not hyde_doc or len(hyde_doc) < 10:
        return query

    return hyde_doc


def get_search_query(query, embed_model, generator, use_hyde=True):
    """
    Returns the embedding to use for FAISS search.

    If use_hyde=True  → embed the fake answer
    If use_hyde=False → embed the original question (old behaviour)
    """

    if use_hyde:
        hyde_doc = generate_hyde_doc(query, generator)
        print(f"🔮 HyDE doc: {hyde_doc[:100]}...")
    else:
        hyde_doc = query

    # Convert to vector for FAISS search
    embedding = embed_model.encode(
        [hyde_doc],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    return embedding, hyde_doc