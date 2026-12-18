"""Standard benchmarks on Stanford's test sentences (2,210 full sentences, with punctuation), so results compare
with published models.
  SST-2: positive (> 0.6) vs negative (<= 0.4) full test sentences, neutral removed (1,821 sentences). Accuracy.
  SST-5: five classes cut at 0.2 / 0.4 / 0.6 / 0.8. Accuracy.
Training data, as in the usual setup: train-split sentences AND all their rated phrases.
Models:
  position (MiniLM vector of the whole sentence -> logistic regression; also the small neural net used before)
  words    (weighted mean of word scores, threshold / cut points fitted on train sentences)
"""
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from fastembed import TextEmbedding
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
TS = json.loads((ROOT / "data/sst_full/token_scores.json").read_text())
info = json.load(open(ROOT / "data/spans/info.json")); V = np.load(ROOT / "data/spans/vecs.npy", mmap_mode="r")
H = np.array([np.nan if h is None else (h + 1) / 2 for h in info["human"]])            # back to 0..1
split = np.array([info["sentences"][s]["split"] for s in info["sentence"]])
emb = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", cache_dir=str(ROOT / "data/models"))


def load(name):
    t = pq.read_table(ROOT / f"data/sst_full/{name}.parquet").to_pydict()
    return [s.replace("|", " ") for s in t["tokens"]], np.array(t["label"]), t["tokens"]


tr_s, tr_y, tr_tok = load("train"); te_s, te_y, te_tok = load("test")
E = lambda xs: (lambda X: X / np.linalg.norm(X, axis=1, keepdims=True))(np.array(list(emb.embed(xs, batch_size=256)), np.float32))
Xtr_s, Xte = E(tr_s), E(te_s)
# training pool: train sentences + rated train phrases (already embedded)
ph = np.where(~np.isnan(H) & (split == "train"))[0]
Xtr = np.vstack([Xtr_s, np.asarray(V[ph], np.float32)]); ytr = np.concatenate([tr_y, H[ph]])


def wmean(tok):
    s = np.array([TS[t.lower()] for t in tok.split("|") if TS.get(t.lower()) is not None])
    w = np.abs(s); return float((w * s).sum() / w.sum()) if len(s) and w.sum() > 0 else 0.0


wtr, wte = np.array([wmean(t) for t in tr_tok]), np.array([wmean(t) for t in te_tok])
cls5 = lambda y: np.digitize(y, [0.2, 0.4, 0.6, 0.8])
res = {}
# ---- SST-2
b_tr, b_te = (ytr > 0.6) | (ytr <= 0.4), (te_y > 0.6) | (te_y <= 0.4)
lr2 = LogisticRegression(C=2.0, max_iter=2000).fit(Xtr[b_tr], ytr[b_tr] > 0.6)
res["SST-2 position (logistic)"] = float((lr2.predict(Xte[b_te]) == (te_y[b_te] > 0.6)).mean())
bt = (tr_y > 0.6) | (tr_y <= 0.4); ths = np.quantile(wtr, np.linspace(.05, .95, 181))
th = ths[np.argmax([((wtr[bt] > t) == (tr_y[bt] > 0.6)).mean() for t in ths])]
res["SST-2 words: weighted mean"] = float(((wte[b_te] > th) == (te_y[b_te] > 0.6)).mean())
# ---- SST-5
lr5 = LogisticRegression(C=2.0, max_iter=3000).fit(Xtr, cls5(ytr))
res["SST-5 position (logistic)"] = float((lr5.predict(Xte) == cls5(te_y)).mean())
# words: cut points that reproduce train class shares
share = np.cumsum(np.bincount(cls5(tr_y), minlength=5))[:-1] / len(tr_y)
cuts = np.quantile(wtr, share)
res["SST-5 words: weighted mean"] = float((np.digitize(wte, cuts) == cls5(te_y)).mean())
res["n_test"] = {"SST-2": int(b_te.sum()), "SST-5": len(te_y)}
json.dump(res, open(ROOT / "results_benchmark_sst.json", "w"), indent=1)
for k, v in res.items():
    print(f"{k:32} {v if isinstance(v, dict) else f'{v:.1%}'}")
