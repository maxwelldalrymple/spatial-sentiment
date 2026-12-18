"""Inputs for the phrase datasets of the word-space app (see dataset.py).

phrases : the 120,000 Stanford phrases of the phrase map sample (viz/spans/data.json), score = position-in-space
          score (small neural net on the phrase vector), human = Stanford rating
both    : all 52,901 words (score = our word score) + those phrases of 2+ words (1-word phrases are the words)
Writes data/sets/<set>/vecs.npz (words = texts, vecs = unit float32) + scores.json (score, human, kind).
"""
import csv, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
S = json.loads((ROOT / "viz/spans/data.json").read_text())
T = (ROOT / "data/spans/spans.txt").read_text().split("\n")
row = {t: i for i, t in enumerate(T)}
V = np.load(ROOT / "data/spans/vecs.npy", mmap_mode="r")
idx = np.array([row[t] for t in S["text"]])
PV = np.asarray(V[idx], np.float32); PV /= np.linalg.norm(PV, axis=1, keepdims=True)
W = np.load(ROOT / "data/embeddings/minilm.npz"); words = list(W["words"]); WV = W["vecs"].astype(np.float32)
ws, wh = {}, {}
for r in csv.DictReader(open(ROOT / "word_scores.csv")):
    ws[r["word"]] = float(r["score"]); wh[r["word"]] = float(r["human_score"]) if r["human_score"] else None


def save(name, texts, vecs, score, human, kind):
    d = ROOT / f"data/sets/{name}"; d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "vecs.npz", words=np.array(texts), vecs=vecs)
    (d / "scores.json").write_text(json.dumps({"score": score, "human": human, "kind": kind}))
    print(f"{name}: {len(texts):,} items")


save("phrases", S["text"], PV, S["position"], S["human"], ["phrase"] * len(PV))
multi = [i for i, L in enumerate(S["length"]) if L >= 2]
save("both", words + [S["text"][i] for i in multi], np.vstack([WV, PV[multi]]),
     [ws[w] for w in words] + [S["position"][i] for i in multi],
     [wh[w] for w in words] + [S["human"][i] for i in multi], ["word"] * len(words) + ["phrase"] * len(multi))
