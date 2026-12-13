# app.py

import streamlit as st
from chunks import build_all_chunks
from embedder import load_embed_model, build_embeddings, build_faiss_index, build_bm25_index
from retriever import load_reranker
from generator import load_generator
from pipeline import ask

# ── Page setup ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Ireland Tourism Assistant",
    page_icon="🍀",
    layout="wide"
)

# ── Custom CSS styling ────────────────────────────────────────────
# WHY: Streamlit has basic styling. CSS lets us make it look professional.
st.markdown("""
<style>
    /* Background colour */
    .stApp {
        background-color: #0d1117;
        color: #e6edf3;
    }

    /* Main title */
    .main-title {
        text-align: center;
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00b09b, #96c93d);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 1rem 0;
    }

    /* Subtitle */
    .subtitle {
        text-align: center;
        color: #8b949e;
        font-size: 1rem;
        margin-bottom: 2rem;
    }

    /* Answer box */
    .answer-box {
        background: linear-gradient(135deg, #1a2332, #1e3a2f);
        border: 1px solid #00b09b;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        line-height: 1.8;
    }

    /* Chunk cards */
    .chunk-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-left: 4px solid #00b09b;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }

    /* HyDE box */
    .hyde-box {
        background: #1a1a2e;
        border: 1px solid #7c3aed;
        border-radius: 8px;
        padding: 1rem;
        font-style: italic;
        color: #a78bfa;
    }

    /* Metric cards */
    .metric-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }

    /* Section badge */
    .badge {
        background: #21262d;
        border: 1px solid #30363d;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 0.75rem;
        color: #8b949e;
        margin-right: 5px;
    }

    /* Sidebar styling */
    .css-1d391kg {
        background-color: #161b22;
    }

    /* Input box */
    .stTextInput input {
        background-color: #161b22 !important;
        border: 1px solid #30363d !important;
        border-radius: 10px !important;
        color: #e6edf3 !important;
        font-size: 1rem !important;
        padding: 0.75rem !important;
    }

    /* Button styling */
    .stButton button {
        background: linear-gradient(90deg, #00b09b, #96c93d);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        width: 100%;
    }

    /* Divider */
    hr {
        border-color: #30363d;
    }
</style>
""", unsafe_allow_html=True)


# ── Load everything ONCE ──────────────────────────────────────────
@st.cache_resource
def load_all():
    chunks_df         = build_all_chunks()
    embed_model       = load_embed_model()
    embeddings, texts = build_embeddings(embed_model, chunks_df)
    faiss_index       = build_faiss_index(embeddings)
    bm25_index        = build_bm25_index(texts)
    reranker          = load_reranker()
    generator         = load_generator()
    return chunks_df, embed_model, faiss_index, bm25_index, reranker, generator


# ── Header ────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🍀 Ireland Tourism Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Powered by RAG • HyDE • Qwen 2.5 • Hybrid Search</div>', unsafe_allow_html=True)
st.divider()


# ── Loading ───────────────────────────────────────────────────────
with st.spinner("⏳ Loading models, please wait..."):
    chunks_df, embed_model, faiss_index, bm25_index, reranker, generator = load_all()


# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")

    use_hyde = st.toggle("🔮 Enable HyDE", value=True,
        help="Generates a fake answer first, then searches with it. Better results!")

    top_k = st.slider("📄 Chunks to retrieve", 3, 15, 8)

    st.divider()

    st.markdown("### 💡 Try These")
    examples = [
        "Things to do in Galway?",
        "How to travel around Ireland?",
        "Plan a 1 day trip to Dublin",
        "Best food in Cork?",
        "Heritage sites in Ireland?",
        "Family trip to Belfast?"
    ]
    for ex in examples:
        if st.button(ex):
            st.session_state["query"] = ex

    st.divider()
    st.markdown("### 📊 Stats")
    st.metric("Total Chunks", f"{len(chunks_df):,}")
    st.metric("Sources", "WikiVoyage + CSV")


# ── Search bar ────────────────────────────────────────────────────
col1, col2, col3 = st.columns([1, 4, 1])
with col2:
    query = st.text_input(
        "",
        key="query",
        placeholder="🔍 Ask anything about Ireland tourism...",
        label_visibility="collapsed"
    )

if not query:
    # ── Show welcome cards when no query ─────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="metric-card">
            <h3>🏛️ Attractions</h3>
            <p style="color:#8b949e">Ask about castles, museums, parks and landmarks</p>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="metric-card">
            <h3>🍽️ Food & Drink</h3>
            <p style="color:#8b949e">Find restaurants, pubs and traditional Irish food</p>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="metric-card">
            <h3>🚌 Transport</h3>
            <p style="color:#8b949e">Get around Ireland by bus, train or car</p>
        </div>""", unsafe_allow_html=True)
    st.stop()


# ── Run pipeline ──────────────────────────────────────────────────
with st.spinner("🔍 Thinking..."):
    output = ask(
        query,
        embed_model, faiss_index, bm25_index,
        chunks_df, reranker, generator,
        use_hyde=use_hyde
    )


# ── Results layout ────────────────────────────────────────────────
left, right = st.columns([3, 1])

with left:
    # ── Mode badge ────────────────────────────────────────────────
    mode_icon = "📅" if output["mode"] == "itinerary" else "❓"
    mode_label = "Itinerary" if output["mode"] == "itinerary" else "Q&A"
    st.markdown(f'<span class="badge">{mode_icon} {mode_label}</span>', unsafe_allow_html=True)

    # ── Answer ────────────────────────────────────────────────────
    st.markdown("### 💡 Answer")
    st.markdown(f'<div class="answer-box">{output["answer"]}</div>', unsafe_allow_html=True)

    # ── HyDE ─────────────────────────────────────────────────────
    if use_hyde and output["hyde_doc"] != query:
        st.markdown("### 🔮 HyDE Search Query")
        st.markdown(f'<div class="hyde-box">"{output["hyde_doc"]}"</div>', unsafe_allow_html=True)

    # ── Retrieved chunks ──────────────────────────────────────────
    st.markdown("### 📄 Retrieved Context")
    for doc in output["retrieved_docs"]:
        st.markdown(f"""
        <div class="chunk-card">
            <span class="badge">Rank {doc['rank']}</span>
            <span class="badge">📂 {doc['section']}</span>
            <span class="badge">🗂️ {doc['source']}</span>
            <p style="margin-top:0.5rem; color:#c9d1d9; font-size:0.9rem">
                {doc['text'][:250]}...
            </p>
        </div>
        """, unsafe_allow_html=True)

with right:
    # ── Hallucination score ───────────────────────────────────────
    rate = output["hallucination_rate"]

    st.markdown("### 🛡️ Quality")

    if rate < 0.3:
        st.markdown(f"""
        <div class="metric-card">
            <h2 style="color:#00b09b">{rate:.0%}</h2>
            <p style="color:#00b09b">✅ Well Grounded</p>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="metric-card">
            <h2 style="color:#f85149">{rate:.0%}</h2>
            <p style="color:#f85149">⚠️ Check Answer</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Source breakdown ──────────────────────────────────────────
    st.markdown("### 📊 Sources")
    sources = {}
    for doc in output["retrieved_docs"]:
        src = doc["source"]
        sources[src] = sources.get(src, 0) + 1

    for src, count in sources.items():
        st.markdown(f"""
        <div class="metric-card" style="margin-bottom:0.5rem">
            <b>{src}</b><br>
            <span style="color:#00b09b">{count} chunks</span>
        </div>""", unsafe_allow_html=True)

    # ── Hallucinated sentences ────────────────────────────────────
    if output["hallucinated_sentences"]:
        st.markdown("### ⚠️ Flagged")
        for s in output["hallucinated_sentences"]:
            st.markdown(f"""
            <div class="metric-card" style="border-left: 3px solid #f85149">
                <p style="font-size:0.8rem; color:#8b949e">{s}</p>
            </div>""", unsafe_allow_html=True)