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