"""
eval.py: RAGAS evaluation.

WHAT IT DOES:
  1. Auto-generates question-answer pairs from our chunks (no manual labelling)
  2. Runs them through the RAG pipeline (retrieve → generate)
  3. Evaluates with RAGAS metrics:
       - faithfulness      : is the answer supported by the retrieved context?
       - answer_relevancy  : does the answer address the question?
       - context_recall    : did we retrieve the relevant chunks?
       - context_precision : are the retrieved chunks actually useful?

"""

import json
import logging
import os
from pathlib import Path
from typing import List

from openai import OpenAI
from datasets import Dataset

from config import RAGAS_SAMPLE_SIZE, TOP_K_FINAL, LOG_DIR, OPENAI_MODEL, RAGAS_RESULTS_FILE
from schema import Chunk
from chunking import load_chunks
from retrieve import Retriever
from pipeline import run_query
from generate import is_refusal

log = logging.getLogger(__name__)
# EVAL_RESULTS_FILE = LOG_DIR / "ragas_results.json"


# -- Step 1: Synthetic Q&A generation ----------------------------------

def generate_question_from_chunk(chunk: Chunk, client: OpenAI) -> str | None:
    """
    Ask the LLM to generate one factual question answerable from this chunk.
    Returns None if generation fails.
    """
    prompt = (
        f"Read the following fitness/nutrition passage and write ONE clear, "
        f"specific question that can be answered directly from the text. "
        f"Only output the question, nothing else.\n\n"
        f"PASSAGE:\n{chunk.text}"
    )
    try:
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=80,
            temperature=0.3,
        )
        q = response.choices[0].message.content.strip()
        return q if q.endswith("?") else q + "?"
    except Exception as e:
        log.warning(f"Q-gen failed for chunk {chunk.chunk_id}: {e}")
        return None


def build_eval_dataset(
    chunks: List[Chunk],
    retriever: Retriever,
    sample_size: int = RAGAS_SAMPLE_SIZE,
) -> tuple[list[dict], dict]:
    """
    Build a RAGAS-compatible dataset by:
      1. Sampling chunks
      2. Generating a question per chunk
      3. Running the full RAG pipeline to get answer + contexts
      4. Using the source chunk text as 'ground_truth'

    Returns list of dicts with keys:
      question, answer, contexts, ground_truth
    """
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    import random
    random.seed(42)
    eligible = [ c for c in chunks
                if c.token_count >= 100 and c.text.lower().count("doi") < 3 ]
    sampled = random.sample(eligible, min(sample_size, len(eligible)))

    stats = {"sampled": len(sampled), "qgen_failed": 0,
             "fallback": 0, "prompt_refusal": 0, "answered": 0,
             "skipped": []}
    rows = []
    for i, chunk in enumerate(sampled):
        log.info(f"Generating eval pair {i+1}/{len(sampled)}…")

        question = generate_question_from_chunk(chunk, client)
        if not question:
            stats["qgen_failed"] += 1
            stats["skipped"].append({"q": chunk.text[:80], "type": "qgen_failed"})
            log.info(f"  Skipping (Q-gen failed) — chunk_id: {chunk.chunk_id}")
            continue

        result = run_query(retriever, question)
        retrieved = result.chunks
        response  = result.response
    
        if response.used_fallback:
            stats["fallback"] += 1
            stats["skipped"].append({"q": question, "type": "fallback"})
            log.info(f"  Skipping (fallback triggered) — q: {question[:50]}")
            continue

        if is_refusal(response.answer):
            stats["prompt_refusal"] += 1
            stats["skipped"].append({"q": question, "type": "prompt_refusal"})
            log.info(f"  Skipping (prompt refusal) - q: {question[:50]}")
            continue

        rows.append({
            "question"    : question,
            "answer"      : response.answer,
            "contexts"    : [c.text for c in retrieved],
            "ground_truth": chunk.text,   # the chunk the question was generated from
        })
    stats["answered"] = len(rows)
    log.info(f"Eval dataset built: {len(rows)} valid pairs : {stats}")
    return rows, stats


# -- Step 2: RAGAS evaluation ---------------------------------------------

def run_ragas_eval(rows: list[dict]) -> dict:
    """
    Run RAGAS metrics on the dataset.

    RAGAS expects a HuggingFace Dataset object with columns:
      question, answer, contexts (List[str]), ground_truth

    Returns a dict of metric_name → float score.
    """
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_recall,
        context_precision,
    )

    if not rows:
        log.error("No eval rows to evaluate. Check Q-gen step.")
        return {}

    required_cols = {"question", "answer", "contexts", "ground_truth"}
    missing = required_cols - set(rows[0].keys())
    if missing:
        log.error(f"Eval rows missing required columns: {missing}")
        return {}

    dataset = Dataset.from_list(rows)

    log.info("Running RAGAS evaluation…")
    result = evaluate(
        dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_recall,
            context_precision,
        ],
    )
    df = result.to_pandas()
    metric_names = ["faithfulness", "answer_relevancy", "context_recall", "context_precision"]

    for m in metric_names:
        nan_count = df[m].isna().sum()
        if nan_count:
            log.warning(f"{m}: {nan_count}/{len(df)} rows returned NaN")

    summary = {m: float(df[m].mean(skipna=True)) for m in metric_names}

    return {
        "summary": summary,
        "per_row": df.to_dict(orient="records"),
    }


# -- Step 3: Save + report -----------------------------------------------

def save_results(result: dict, rows: list[dict], stats: dict) -> None:

    output = {
        "summary": result["summary"],
        "per_row": result["per_row"],
        "num_pairs": len(rows),
        "sample_pairs": rows[:3],  # save first 3 for inspection
        "stats": stats,
    }
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(RAGAS_RESULTS_FILE, "w") as f:
        json.dump(output, f, indent=2)
    log.info(f"Results saved → {RAGAS_RESULTS_FILE}")


def print_report(result: dict) -> None:
    summary = result["summary"]

    print("\n" + "=" * 50)
    print("RAGAS EVALUATION RESULTS")
    print("=" * 50)
    for metric, score in summary.items():
        bar = "█" * int(score * 20)
        status = "✓" if score >= 0.7 else ("~" if score >= 0.5 else "✗")
        print(f"  {status} {metric:<25} {score:.3f}  {bar}")
    print("=" * 50)
    print("  ✓ ≥ 0.7 (good)  ~  0.5-0.7 (tune)  ✗ < 0.5 (fix)")

    nan_metrics = [m for m, s in summary.items() if s != s]  # NaN check
    if nan_metrics:
        print(f"  ⚠ NaN detected in: {', '.join(nan_metrics)} — check logs")

# -- CLI entry point -----------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    
    chunks    = load_chunks()
    retriever = Retriever()

    rows, stats   = build_eval_dataset(chunks, retriever)
    result = run_ragas_eval(rows)
    save_results(result, rows, stats)
    print_report(result)
    print(f"\nAnswered {stats['answered']} of {stats['sampled']} | {stats}")
