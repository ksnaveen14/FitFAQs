"""
app.py -: Streamlit frontend.

WHAT IT DOES:
  - Clean chat interface for fitness/nutrition Q&A
  - Shows retrieved citations in expandable sections below each answer
  - Sidebar: upload new documents, rebuild index, show RAGAS scores
  - Session state preserves conversation history
  - Displays fallback warning when retrieval confidence is low

"""

import os
import shutil
import json
import streamlit as st

from config import DATA_RAW, LOG_DIR, FALLBACK_MESSAGE, RAGAS_RESULTS_FILE
from ingest import load_documents
from chunking import chunk_documents, save_chunks
from embed import build_and_save_index
from retrieve import Retriever
from pipeline import run_query

from deploy_assets import ensure_index
IS_DEPLOYED = os.environ.get("FITRAG_DEPLOYED") == "1"

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FitRAG - Fitness & Nutrition Assistant",
    page_icon="💪",
    layout="wide",
)


# ── Session state init ─────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "retriever" not in st.session_state:
    st.session_state.retriever = None


# ── Helper: load or reload retriever ──────────────────────────────────────
@st.cache_resource(show_spinner="Loading retrieval models…")
def get_retriever() -> Retriever:
    """
    Load once, cache across all sessions.
    st.cache_resource keeps this in memory - we don't reload the
    embedding model + FAISS index on every query.
    """
    return Retriever()


# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")
    st.markdown("---")

    if not IS_DEPLOYED:
        # Document upload
        st.subheader("📄 Upload Documents")
        uploaded_files = st.file_uploader(
            "Upload fitness/nutrition docs (.txt or .pdf)",
            type=["txt", "pdf"],
            accept_multiple_files=True,
        )

        if uploaded_files:
            for f in uploaded_files:
                dest = DATA_RAW / f.name
                dest.write_bytes(f.read())
            st.success(f"Uploaded {len(uploaded_files)} file(s) to data/raw/")

        # Rebuild index
        if st.button("🔄 Rebuild Index", help="Re-ingest, chunk, embed, and index all documents"):
            with st.spinner("Rebuilding index… this may take a minute."):
                try:
                    pages  = load_documents()
                    chunks = chunk_documents(pages)
                    save_chunks(chunks)
                    build_and_save_index()
                    # Clear the cached retriever so it reloads fresh
                    st.cache_resource.clear()
                    st.session_state.retriever = None
                    st.success("✓ Index rebuilt successfully!")
                except Exception as e:
                    st.error(f"Index rebuild failed: {e}")
    else:
        st.caption("Corpus is fixed: 15 official guideline PDFs.")

    st.markdown("---")

    # RAGAS scores
    st.subheader("📊 Eval Scores")
    ragas_file = RAGAS_RESULTS_FILE
    if ragas_file.exists():
        with open(ragas_file) as f:
            results = json.load(f)
        scores = results.get("summary", {})
        for metric, score in scores.items():
            label = metric.replace("_", " ").title()
            st.metric(label=label, value=f"{score:.3f}")
        st.caption(f"Based on {results.get('num_pairs', '?')} eval pairs")
    else:
        st.info("No eval results yet. Run `python eval.py` to generate.")

    st.markdown("---")
    st.caption("FitRAG · Portfolio RAG Project · Built with FAISS + BM25 + OpenAI")


# ── Main UI ────────────────────────────────────────────────────────────────
st.title("💪 FitRAG - Fitness & Nutrition Assistant")
st.caption(
    "Ask questions about exercise, nutrition, meal planning, and healthy living. "
    "Answers are grounded in uploaded documents with source citations."
)

if IS_DEPLOYED:
    with st.spinner("First start: downloading index…"):
        ensure_index()
    
# Load retriever (from cache or fresh)
try:
    retriever = get_retriever()
except FileNotFoundError:
    st.warning(
        "⚠️ No index found. Upload documents and click **Rebuild Index** in the sidebar, "
        "or run `python chunk.py && python embed.py` to build from the command line."
    )
    st.stop()

# Display chat history
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("citations"):
            with st.expander(f"📚 {len(msg['citations'])} Source(s) Used"):
                for c in msg["citations"]:
                    page_part = f"  - Page {c['page']}" if c["page"] > 0 else ""
                    st.markdown(
                        f"**{c['source']}** {page_part}  *(relevance: {c['rrf_score']:.3f})*"
                    )
                    st.caption(c["excerpt"])
                    st.divider()

# Chat input
if prompt := st.chat_input("Ask about fitness or nutrition…"):
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.chat_history.append({"role": "user", "content": prompt})

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer…"):
            result = run_query(retriever, prompt)
            chunks = result.chunks
            response = result.response

        if response.used_fallback:
            st.warning("⚠️ Low retrieval confidence - showing fallback response.")

        st.markdown(response.answer)

        citations_dicts = []
        if response.citations:
            with st.expander(f"📚 {len(response.citations)} Source(s) Used"):
                for c in response.citations:
                    page_part = f"  - Page {c.page}" if c.page > 0 else ""
                    st.markdown(
                        f"**{c.source}** {page_part}  *(relevance: {c.rrf_score:.3f})*"
                    )
                    st.caption(c.excerpt)
                    st.divider()
                    citations_dicts.append({
                        "source"   : c.source,
                        "page"     : c.page,
                        "excerpt"  : c.excerpt,
                        "rrf_score": c.rrf_score,
                    })

    # Save to history
    st.session_state.chat_history.append({
        "role"     : "assistant",
        "content"  : response.answer,
        "citations": citations_dicts,
    })
