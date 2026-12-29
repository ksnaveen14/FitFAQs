import json, statistics as s
for f in ["logs/ragas_bge_gpt-4o-mini.json", "logs/ragas_minilm_gpt-4o-mini.json"]:
    rows = json.load(open(f))["per_row"]
    for m in ["answer_relevancy", "context_precision"]:
        v = [r[m] for r in rows if r[m] == r[m]]   # drop NaN
        print(f, m, f"mean={s.mean(v):.3f} se={s.stdev(v)/len(v)**.5:.3f} n={len(v)}")
