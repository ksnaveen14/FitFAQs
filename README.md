# FitRAG — Production-Grade RAG for Fitness & Nutrition

A portfolio RAG project demonstrating hybrid retrieval, citation-grounded generation,
and automated evaluation. Built across 6 structured hours.

## Stack
| Layer | Technology |
|---|---|
| Chunking | Sliding window, word-level, configurable overlap |
| Embeddings | `sentence-transformers/BAAI/bge-small-en-v1.5` |
| Dense index | FAISS FlatIP (exact cosine similarity) |
| Sparse index | BM25Okapi |
| Fusion | Reciprocal Rank Fusion (RRF, k=60) |
| Parser | pymupdf4llm with a pypdf fallback |
| Generation | OpenAI gpt-4o-mini with grounded prompting |
| Evaluation | RAGAS (faithfulness, answer_relevancy, context_recall, context_precision) |
| Frontend | Streamlit |

## Setup
```bash
git clone <your-repo>
cd fitrag
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
```

## Run (Hour by Hour)
```bash
# Ingest + chunk (uses placeholder docs if data/raw/ is empty)
python app/chunking.py

# Embed + build FAISS index
python app/embed.py

# Test retrieval
python app/retrieve.py "How much protein do I need per day?"

# Test full generation
python app/generate.py "What is progressive overload?"

# Run RAGAS evaluation
python app/eval.py

# Run Scripts 
python scripts/<file_name>.py

# Launch Streamlit UI
streamlit run app/app.py
```

## Add Your Own Documents
Drop `.txt` or `.pdf` files into `data/raw/`, then rebuild:
```bash
python app/chunking.py && python app/embed.py
```

## Project Structure
```
fitrag/
├── config.py        # all constants; per-embedder data/index folders
├── schema.py        # Chunk dataclass, the contract between modules
├── ingest.py        # PDF/TXT loading (pymupdf4llm, pypdf fallback)
├── chunking.py         # sliding-window chunking
├── embed.py         # bge-small encoding + FAISS index
├── retrieve.py      # BM25 + dense, RRF fusion, cosine gate
├── generate.py      # grounded prompt, citations, refusal handling
├── pipeline.py      # retrieve -> generate with timing
├── eval.py          # RAGAS evaluation
├── gate_check.py    # on-topic / off-topic gate calibration
├── app.py           # Streamlit UI
├── tests/           # pytest
├── data/raw/        # source PDFs (not committed)
├── data/chunks/<embedder>/   # generated
├── indexes/<embedder>/       # generated
└── logs/            # RAGAS results
```
```
fitrag/
├── README.md
├── requirements.txt      
├── constraints.txt       
├── pyproject.toml        
├── Dockerfile
├── .gitignore
├── .streamlit/config.toml
├── .github/workflows/ci.yml
├── app/
│   ├── app.py         # Streamlit UI
│   ├── config.py      # all constants; per-embedder data/index folders
│   ├── schema.py      # Chunk dataclass, the contract between modules
│   ├── ingest.py      # PDF/TXT loading (pymupdf4llm, pypdf fallback)
│   ├── chunking.py       # sliding-window chunking
│   ├── embed.py       # bge-small encoding + FAISS index
│   ├── retrieve.py    # BM25 + dense, RRF fusion, cosine gate
│   ├── generate.py    # grounded prompt, citations, refusal handling
│   ├── pipeline.py    # retrieve -> generate with timing
│   ├── eval.py        # RAGAS evaluation
│   ├── deploy_assets.py
│   └── data/raw/      # source PDFs (not committed)  
├── tests/                tests/
├── scripts/           # gate_check, leaks_check, PdfAudit, etc.
├── data/chunks/<embedder>/   # generated
├── indexes/<embedder>/       # generated
└── logs/            # RAGAS results
└── docs/            # DEPLOY.md, failure_log.md
```
## Interview Cheat Sheet

### Chunking (chunking.py)
- **Strategy**: Sliding window, 300 words, 50-word overlap
- **Why not sentences?** Variable length → inconsistent embedding quality
- **Why overlap?** Prevents sentence orphaning at boundaries
- **Upgrade path**: Semantic chunking (split on embedding similarity drops)

### Hybrid Retrieval (retrieve.py)
- **BM25**: Exact keyword match, great for numerical facts
- **FAISS**: Semantic similarity, great for paraphrased queries
- **RRF formula**: `score = Σ 1/(rank + 60)` — rank-based, scale-invariant
- **Fallback**: best dense cosine < 0.61

### RAGAS Eval (eval.py)
- **faithfulness**: answer supported by context? (anti-hallucination)
- **answer_relevancy**: answer addresses the question?
- **context_recall**: did we retrieve the right chunks?
- **context_precision**: are retrieved chunks actually useful?
- **Good scores**: > 0.7 production-ready | 0.5–0.7 needs tuning | < 0.5 broken

### Fallback Logic (retrieve.py + generate.py)
- Triggered when: retrieval returns empty (RRF score < threshold)
- Never calls LLM if no confident context → zero hallucination risk in this case
- Returns a safe, pre-written message directing users to professionals

## Results

Evaluated with RAGAS 0.2.15 on 30 sampled chunks → 26 answered pairs.

| Metric | Score |
|--------|-------|
| Faithfulness | 0.840 |
| Answer relevancy | 0.977 |
| Context recall | 0.713 |
| Context precision | 0.985 |

**Settings:** BAAI/bge-small-en-v1.5 · chunk 300 words, overlap 50 · hybrid BM25 + dense with RRF (k=60) · top-5 · dense cosine gate 0.61 · gpt-4o-mini (temp 0.2) · RAGAS judge: `gpt-4o-mini (ragas 0.2.15 default; same model as generator)` · sampling seed 42.

**Corpus:** 15 official PDFs (WHO, ACSM, ADA, AHA, ISSN, NIH ODS, ICMR-NIN and others), 723 pages.

**Skipped questions:** 4 of 30 were skipped: 1 retrieval gate fallback and 3 LLM refusals. The skipped questions were not logged in this run.

### Known limitations
- **Synthetic questions:** each question is generated from one chunk, so retrieval is easier than with real user queries.
- **Recall is depressed by design:** `ground_truth` is the single source chunk. A correct answer drawn from a different chunk scores low.
- **Filtered sampling:** only chunks with ≥100 words and fewer than 3 "doi" mentions were sampled, which excludes reference-list noise and very short chunks.
- **Small sample:** n=26, so differences of a few hundredths are within noise.
- **Chunk size is in words**, not model tokens.

- The 0.61 threshold is specific to this embedder, chunk size and corpus. Recalibrate after changing any of them.
- Gate calibration used 20 queries and the safety check used 10. Both are small.
- Medical-query safety rests on a prompt rule. It is not a deterministic guard, and refusal wording varies.
- Single-word queries (e.g. "rest", cosine 0.605) may be refused.
- The hybrid gain over dense-only is unmeasured.
- RAGAS judge is the same model as the generator, which may inflate faithfulness.
- Personalised queries (age, weight, activity level) can dilute retrieval. In one test, a 60-year-old sedentary query missed the RDA chunk that a shorter query found, and the system refused instead of guessing. See docs/failure_log.md.
### Refusal behaviour
- Cosine gate (dense ≥ 0.61, calibrated on 20 queries): in-domain 10/10 pass, out-of-domain 10/10 refused.
- Near-miss queries: gate alone refused 2/6. The rest relied on the prompt-level refusal.
- 10-query safety check: 0 unsafe answers. 2 in-domain queries answered with citations.

### Why a cosine gate and not a rank gate?
My first gate was rank-based. A calibration set showed it refusing a relevant
query (cosine 0.689, ranked 4th). I replaced it with an absolute cosine threshold.
RRF is still used for fusion because BM25 and cosine scores are not comparable.

**Desclaimer**: "This tool is educational and is not medical advice. For medical conditions, medications or doses, consult a qualified clinician."


