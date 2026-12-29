"""
config.py — Single source of truth.
"""

import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
DATA_RAW   = BASE_DIR / "data" / "raw"       # drop your PDFs / TXTs here
# DATA_CHUNKS = BASE_DIR / "data" / "chunks"   # chunk.py writes here
# INDEX_DIR  = BASE_DIR / "indexes"            # embed.py writes FAISS index here
LOG_DIR    = BASE_DIR / "logs"


# ── Switch models by changing ONLY this line ───────────────────
ACTIVE = "bge"          # "bge" or "minilm"

EMBEDDERS = {
    "bge": dict(
        name="BAAI/bge-small-en-v1.5", dim=384,
        query_prefix="Represent this sentence for searching relevant passages: ",
        chunk_size=300,
        min_cosine=0.61,  
    ),
    "minilm": dict(
        name="all-MiniLM-L6-v2", dim=384,
        query_prefix="",
        chunk_size=180,
        min_cosine=0.31,
    ),
}
_e = EMBEDDERS[ACTIVE]
EMBED_MODEL        = _e["name"]
EMBED_DIM          = _e["dim"]
EMBED_QUERY_PREFIX = _e["query_prefix"]

# ── Chunking ───────────────────────────────────────────────────────────────
CHUNK_SIZE         = _e["chunk_size"]
CHUNK_OVERLAP      = 50 # overlap so sentences at boundaries aren't orphaned

MIN_DENSE_COSINE   = _e["min_cosine"]

# ── LLM ───────────────────────────────────────────────────────────────────
OPENAI_MODEL      = "gpt-4o-mini"
OPENAI_MAX_TOKENS = 512
OPENAI_TEMPERATURE = 0.2   # low = factual, deterministic. Interview: explain tradeoff.

# Separate folders per embedder, so switching never needs rm -rf
DATA_CHUNKS = BASE_DIR / "data" / "chunks" / ACTIVE
INDEX_DIR   = BASE_DIR / "indexes" / ACTIVE
RAGAS_RESULTS_FILE = LOG_DIR / f"ragas_{ACTIVE}_{OPENAI_MODEL}.json"

####################

for _dir in [DATA_RAW, DATA_CHUNKS, INDEX_DIR, LOG_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ── Retrieval ─────────────────────────────────────────────────────────────
TOP_K_DENSE  = 5    # FAISS returns top-5 dense hits
TOP_K_SPARSE = 5    # BM25 returns top-5 sparse hits
TOP_K_FINAL  = 5    # after RRF fusion, keep top-5 for LLM context
RRF_K        = 60   # Reciprocal Rank Fusion constant (standard = 60)


# ── RAGAS Eval ────────────────────────────────────────────────────────────
RAGAS_SAMPLE_SIZE = 30   # number of Q&A pairs to auto-generate for eval

# ── Fallback ──────────────────────────────────────────────────────────────
FALLBACK_MESSAGE = (
    "I couldn't find relevant information in the fitness/nutrition documents. "
    "Please consult a certified nutritionist or trainer for personalised advice."
)
REFUSAL_MARKERS = ("don't have enough information", "can't advise on medical")
