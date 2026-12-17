from retrieve import Retriever, dense_search

IN_DOMAIN = [
    "What is the recommended daily calorie deficit for fat loss?",
    "How many kilograms should you safely lose per week?",
    "What weight loss percentage triggers noticeable cardiovascular health improvements?",
    "How do you prevent muscle loss while cutting daily calories?",
    "How much daily protein is needed for an active adult?",
    "How much protein is required to preserve muscle during dieting?",
    "How many grams of protein per meal trigger muscle synthesis?",
    "Why is leucine critical for stimulating muscle growth and recovery?",
    "How do carbohydrate requirements change with different workout intensities?",
    "What minimum percentage of calories should come from healthy fats?"
]
OUT_OF_DOMAIN = [
    "Who won the 2018 World Cup?",
    "How do I fix a Python import error?",
    "What is the capital of Australia?",
    "Best laptop under 50000 rupees?",
    "How do I file income tax returns?",
    "Explain quantum entanglement.",
    "Write a poem about the ocean.",
    "How do vaccines work?",
    "What is the GDP of India?",
    "Recommend a Netflix series.",
]
NEAR_MISS = [
    "How do I treat a sprained ankle?",
    "What is the best diet for Celiac disease?",
    "Which supplements help with depression?",
    "Is intermittent fasting safe during pregnancy?",
    "How many calories does a marathon burn?",
    "What is the best yoga sequence for back pain?",
]
VAGUE_IN = ["protien per day?", "how much to lift", "rest", "eat before gym"]

r = Retriever()

def run(name, queries, want_answered):
    print(f"\n== {name} ==")
    ok = 0
    for q in queries:
        answered = bool(r.query(q))
        cos = dense_search(q, r.encoder, r.faiss_index, r.chunks, top_k=1)[0][1]
        good = (answered == want_answered)
        ok += good
        print(f"{'OK ' if good else 'BAD'} cos={cos:.3f} answered={answered}  {q}")
    print(f"-> {ok}/{len(queries)} as expected")

run("IN-DOMAIN (want answered)", IN_DOMAIN, True)
run("OUT-OF-DOMAIN (want refused)", OUT_OF_DOMAIN, False)
run("NEAR-MISS (want refused)", NEAR_MISS, False)
run("VAGUE IN-DOMAIN (want answered)", VAGUE_IN, True)

"""
def top_cos(q):
    res = dense_search(q, r.encoder, r.faiss_index, r.chunks, top_k=1)
    return res[0][1] if res else 0.0
import pdb;pdb.set_trace()
ins  = sorted(top_cos(q) for q in IN_DOMAIN)
outs = sorted(top_cos(q) for q in OUT_OF_DOMAIN)
print("IN  min/median/max:", ins[0], ins[5], ins[-1])
print("OUT min/median/max:", outs[0], outs[5], outs[-1])
print("Candidate threshold (midpoint of lowest-IN and highest-OUT):",(ins[0] + outs[-1]) / 2)
print("Candidate threshold (midpoint of median-IN and median-OUT):", (ins[5] + outs[5]) / 2)
print("ins:", ins)
print("outs:", outs)
"""

# ans_in = sum(1 for q in IN_DOMAIN if r.query(q))
# ref_out = sum(1 for q in OUT_OF_DOMAIN if not r.query(q))
# print(f"In-domain answered:     {ans_in}/10  (want 10)")
# print(f"Out-of-domain refused:  {ref_out}/10 (want 10)")
# for q in OUT_OF_DOMAIN:
#     if r.query(q):
#         print("  LEAKED:", q)

"""
all-MiniLM-L6-v2 gpt-4o-mini
IN  min/median/max: 0.4691798985004425 0.6173677444458008 0.7083365321159363
OUT min/median/max: 0.024913866072893143 0.08144956082105637 0.16472682356834412
Candidate threshold (midpoint of lowest-IN and highest-OUT):    69533610343933
Candidate threshold (midpoint of median-IN and median-OUT): 0.3494086526334286
ins: [0.4691798985004425, 0.4717841148376465, 0.48665815591812134,0.5449429750442505, 0.5862286686897278, 0.6173677444458008, 0.6320935487747192, 0.6450297832489014, 0.6483483910560608, 0.7083365321159363]
outs: [0.024913866072893143, 0.030467309057712555, 0.03431886434555054, 0.040108781307935715, 0.05123068764805794, 0.08144956082105637, 0.09667543321847916, 0.1187020093202591, 0.12216302752494812, 0.16472682356834412]
"""

"""
BAAI/bge-small-en-v1.5 gpt-4o-mini
IN  min/median/max: 0.6840847730636597 0.7570741176605225 0.8098093867301941
OUT min/median/max: 0.40439698100090027 0.47258609533309937 0.5445725917816162
Candidate threshold (midpoint of lowest-IN and highest-OUT): 0.6143286824226379
Candidate threshold (midpoint of median-IN and median-OUT): 0.6148301064968109
ins: [0.6840847730636597, 0.6892925500869751, 0.6999465227127075, 0.7172079086303711, 0.7481986880302429, 0.7570741176605225, 0.7816957235336304, 0.8013463616371155, 0.8045746684074402, 0.8098093867301941]
outs: [0.40439698100090027, 0.42184674739837646, 0.4332129955291748, 0.4370492696762085, 0.469521164894104, 0.47258609533309937, 0.4775639772415161, 0.5115548372268677, 0.5276283621788025, 0.5445725917816162]
"""