"""Does a phrase's position in the vector space predict how people rate it, better than combining word scores?

Train / test split by Stanford's own sentence split: a span belongs to the first sentence it appears in, and train
sentences come first, so a test span's exact text never appears in training (no leakage of identical phrases).
Position models (input = the span's 384-D MiniLM vector, target = Stanford human score -1..+1):
  ridge : linear (one direction in the space = sentiment)
  knn   : similarity-weighted average human score of the 10 nearest rated training spans
  mlp   : small neural net (256, 128)
Compared on the same test spans with the best word-combining methods. Output: results_span_position.json
"""
import json, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

ROOT = Path(__file__).resolve().parent.parent
info = json.load(open(ROOT / "data/spans/info.json")); M = np.load(ROOT / "data/spans/metrics.npy")
V = np.load(ROOT / "data/spans/vecs.npy", mmap_mode="r")
H = np.array([np.nan if h is None else h for h in info["human"]]); L = np.array(info["length"])
split = np.array([info["sentences"][s]["split"] for s in info["sentence"]])
ok = ~np.isnan(H) & ~np.isnan(M[:, 0])
tr, te = np.where(ok & (split == "train"))[0], np.where(ok & (split == "test"))[0]
print(f"train spans {len(tr):,}  test spans {len(te):,}")
Xtr, Xte = np.asarray(V[tr], np.float32), np.asarray(V[te], np.float32); ytr, yte = H[tr], H[te]

preds = {}
t = time.time(); preds["position: ridge"] = Ridge(alpha=1.0).fit(Xtr, ytr).predict(Xte); print(f"ridge {time.time()-t:.0f}s")
t = time.time(); kc = ROOT / "data/spans/knn_test_preds.npy"
if kc.exists():
    out = np.load(kc)
else:
    out = np.empty(len(te))
    for a in range(0, len(te), 4096):
        s = Xte[a:a + 4096] @ Xtr.T; top = np.argpartition(-s, 10, axis=1)[:, :10]
        w = np.maximum(np.take_along_axis(s, top, 1), 1e-6) ** 4; out[a:a + 4096] = (w * ytr[top]).sum(1) / w.sum(1)
    np.save(kc, out)
preds["position: knn"] = out; print(f"knn {time.time()-t:.0f}s")
t = time.time()
preds["position: mlp"] = MLPRegressor(hidden_layer_sizes=(256, 128), alpha=1e-3, early_stopping=True, max_iter=200, random_state=0).fit(Xtr, ytr).predict(Xte)
print(f"mlp {time.time()-t:.0f}s")
meth = info["methods"]
for m in ["wmean_strength", "mean", "midrange", "sum"]:
    preds[f"words: {m}"] = M[te, meth.index(m)]

buckets = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 15), (16, 99)]
res = {}
for name, p in preds.items():
    r = {"rho": float(spearmanr(p, yte).statistic), "r": float(np.corrcoef(p, yte)[0, 1])}
    # sign accuracy on clearly-felt spans (|human| > 0.2): does it get the side right?
    c = np.abs(yte) > 0.2; r["sign_acc"] = float((np.sign(p[c] - np.median(p)) == np.sign(yte[c])).mean())
    r["by_length"] = {f"{a}-{b}": float(spearmanr(p[(L[te] >= a) & (L[te] <= b)], yte[(L[te] >= a) & (L[te] <= b)]).statistic) for a, b in buckets}
    res[name] = r
# full sentences only (the hardest case)
full = np.array([len(info["sentences"][info["sentence"][i]]["text"].split()) == L[i] for i in te])
for name, p in preds.items():
    res[name]["full_sentences_rho"] = float(spearmanr(p[full], yte[full]).statistic)
json.dump(res, open(ROOT / "results_span_position.json", "w"), indent=1)
print(f"\n{'method':24} {'rho':>6} {'sign':>6} {'sent':>6}   " + " ".join(f"{a}-{b}".rjust(6) for a, b in buckets))
for name in sorted(res, key=lambda k: -res[k]["rho"]):
    r = res[name]
    print(f"{name:24} {r['rho']:+.3f} {r['sign_acc']:.3f} {r['full_sentences_rho']:+.3f}   " + " ".join(f"{v:+.2f}".rjust(6) for v in r["by_length"].values()))
print(f"(full test sentences: {full.sum():,})")
