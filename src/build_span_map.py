"""Data for the phrase map (viz/spans.html).

Sample: 70,000 spans people rated + 50,000 others (all with at least one scored word), out of 1.95 million.
Layouts (UMAP 3D, cosine, on the 384-D MiniLM vectors; cached in data/spans/):
  spans    : the sampled phrases alone
  combined : the same phrases + all 52,901 single words, in one shared space
Colour options per phrase (each shown as a percentile so methods on different scales compare fairly):
  human (Stanford), position (small neural net on the phrase vector; trained on train-split spans), and all 19
  word-combining methods from build_spans.py.
Output: viz/spans/data.json
"""
import json, time
from pathlib import Path
import numpy as np
import umap
from sklearn.neural_network import MLPRegressor

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "viz/spans"; OUT.mkdir(exist_ok=True)
info = json.load(open(ROOT / "data/spans/info.json")); M = np.load(ROOT / "data/spans/metrics.npy")
V = np.load(ROOT / "data/spans/vecs.npy", mmap_mode="r"); T = (ROOT / "data/spans/spans.txt").read_text().split("\n")
H = np.array([np.nan if h is None else h for h in info["human"]]); L = np.array(info["length"])
split = np.array([info["sentences"][s]["split"] for s in info["sentence"]])
has = ~np.isnan(M[:, 0])
rng = np.random.default_rng(0)
rated = np.where(has & ~np.isnan(H))[0]; other = np.where(has & np.isnan(H))[0]
S = np.sort(np.concatenate([rng.choice(rated, 70000, replace=False), rng.choice(other, 50000, replace=False)]))
X = np.asarray(V[S], np.float32)

# position score: neural net trained on train-split rated spans (same as span_position_test.py)
tr = np.where(has & ~np.isnan(H) & (split == "train"))[0]
net = MLPRegressor(hidden_layer_sizes=(256, 128), alpha=1e-3, early_stopping=True, max_iter=200, random_state=0)
net.fit(np.asarray(V[tr], np.float32), H[tr]); P = np.clip(net.predict(X), -1, 1)
in_train = np.isin(S, tr)


def cached(name, make):
    f = ROOT / f"data/spans/{name}.npy"
    if f.exists():
        return np.load(f)
    t = time.time(); Y = make(); np.save(f, Y); print(f"{name}: {time.time() - t:.0f}s", flush=True); return Y


def bulk(Y):
    Y = Y - np.median(Y, 0); return Y / np.percentile(np.abs(Y), 98)


lay_s = bulk(cached("umap_spans", lambda: umap.UMAP(n_components=3, n_neighbors=30, min_dist=0.1, metric="cosine",
                                                    random_state=0).fit_transform(X)))
W = np.load(ROOT / "data/embeddings/minilm.npz"); wv, words = W["vecs"].astype(np.float32), list(W["words"])
lay_c = bulk(cached("umap_combined", lambda: umap.UMAP(n_components=3, n_neighbors=30, min_dist=0.1, metric="cosine",
                                                       random_state=0).fit_transform(np.vstack([X, wv]))))
wscore = {r.split(",")[0]: float(r.split(",")[1]) for r in (ROOT / "word_scores.csv").read_text().split("\n")[1:] if r}


def pct(x):
    """-100..100 by rank within the sample (0 = middle)."""
    r = np.argsort(np.argsort(x)); return np.round((r / (len(x) - 1) * 2 - 1) * 100).astype(int).tolist()


meth = info["methods"]
colour = {"human": [None if np.isnan(h) else int(round(h * 100)) for h in H[S]],
          "position": pct(P)}
colour.update({m: pct(M[S, k]) for k, m in enumerate(meth)})
data = {"methods": ["human", "position"] + meth, "text": [T[i] for i in S], "length": L[S].tolist(),
        "human": [None if np.isnan(h) else round(float(h), 3) for h in H[S]], "position": np.round(P, 3).tolist(),
        "in_train": in_train.tolist(), "raw": {m: np.round(M[S, k], 3).tolist() for k, m in enumerate(meth)},
        "colour": colour,
        "xyz": {"spans": np.round(lay_s, 4).ravel().tolist(), "combined": np.round(lay_c[:len(S)], 4).ravel().tolist()},
        "words": {"text": words, "xyz": np.round(lay_c[len(S):], 4).ravel().tolist(),
                  "score": [round(wscore.get(w, 0.0), 3) for w in words]}}
json.dump(data, open(OUT / "data.json", "w"), separators=(",", ":"))
print(f"wrote viz/spans/data.json ({(OUT / 'data.json').stat().st_size / 1e6:.0f} MB): {len(S):,} phrases + {len(words):,} words")
