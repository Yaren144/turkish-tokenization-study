# Preliminary test: how well do embedding models separate Turkish paraphrases
# from misleading look-alike queries, at different similarity thresholds?
# Step 7 (next) - first version, run once in Google Colab.
# Run locally:  pip install sentence-transformers pandas  ->  python threshold_test.py
import pandas as pd
from sentence_transformers import SentenceTransformer, util

MODELS = [
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "BAAI/bge-m3",
]
THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

df = pd.read_csv("data/pairs.csv")
rows = []
for name in MODELS:
    model = SentenceTransformer(name)
    a = model.encode(df.query_a.tolist(), normalize_embeddings=True)
    b = model.encode(df.query_b.tolist(), normalize_embeddings=True)
    df[name] = [float(util.cos_sim(x, y)) for x, y in zip(a, b)]
    for t in THRESHOLDS:
        hit = df[name] >= t
        same = df.label == "same"
        tp, fp = (hit & same).sum(), (hit & ~same).sum()
        rows.append({
            "model": name.split("/")[-1], "threshold": t,
            "hit_rate_same": round(tp / same.sum(), 2),        # paraphrases correctly matched
            "false_hit_rate": round(fp / (~same).sum(), 2),    # misleading pairs wrongly matched
            "precision": round(tp / (tp + fp), 2) if tp + fp else None,
        })

res = pd.DataFrame(rows)
print(res.to_string(index=False))
print("\nFalse hits at 0.80 by pair type:")
for name in MODELS:
    wrong = df[(df.label == "different") & (df[name] >= 0.80)]
    print(name.split("/")[-1], wrong.type.value_counts().to_dict())
res.to_csv("results/threshold_results.csv", index=False)
df.to_csv("results/pairs_with_scores.csv", index=False)
