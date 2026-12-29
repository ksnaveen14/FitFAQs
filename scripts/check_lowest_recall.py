import json,math
from app.config import RAGAS_RESULTS_FILE as ragas_results_file

rows = json.load(open(ragas_results_file))["per_row"]

# print(list(rows[0].keys()))
# rows = [r for r in rows if r.get("context_recall") == r.get("context_recall")]
# rows.sort(key=lambda r: r["context_recall"])
# for r in rows[:6]:
#     print(round(r["context_recall"], 2), "|", r.get("user_input") or r.get("question"))

def rec(r):
    v = r.get("context_recall")
    return v if isinstance(v, (int, float)) and not math.isnan(v) else None

print("NaN recall rows:", sum(rec(r) is None for r in rows))
for r in sorted((r for r in rows if rec(r) is not None), key=rec)[:8]: # type: ignore
    print(round(rec(r), 2), "|", r.get("user_input") or r.get("question"))