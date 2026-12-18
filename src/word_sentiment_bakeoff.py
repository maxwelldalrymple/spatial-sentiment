"""Bake-off: which method best turns a word's embedding into a sentiment score (-1..+1)?

Accuracy = how well scores match human ratings on words the method never saw (10-fold cross-validation).
Metrics: Pearson r (closeness of the numbers), sign accuracy on clearly polar words (|human| >= 0.25).
Human ceiling: how well two independent human rating sets (Warriner vs NRC VAD) agree on shared words.
"""
import sys, json; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from word_ratings import ALL

ROOT = Path(__file__).resolve().parent.parent
E = np.load(ROOT / "data/embeddings/minilm.npz")
WORDS, VECS = list(E["words"]), E["vecs"]
IDX = {w: i for i, w in enumerate(WORDS)}
GOLD = {name: load() for name, load in ALL.items()}

POS_SEEDS = "good nice excellent positive fortunate correct superior".split()
NEG_SEEDS = "bad nasty poor negative unfortunate wrong inferior".split()  # Turney & Littman 2003


def metrics(pred, gold):
    pred, gold = np.asarray(pred), np.asarray(gold)
    polar = np.abs(gold) >= 0.25
    return {"r": float(pearsonr(pred, gold)[0]),
            "sign_acc": float(np.mean(np.sign(pred[polar] - np.median(pred)) == np.sign(gold[polar]))),
            "n": int(len(gold))}


# ---------- unsupervised: only 14 seed words ----------
def seed_axis():
    axis = VECS[[IDX[w] for w in POS_SEEDS]].mean(0) - VECS[[IDX[w] for w in NEG_SEEDS]].mean(0)
    return VECS @ axis


def sentprop(k=10, alpha=0.9, iters=30):
    """Label propagation over a k-nearest-neighbour graph (SentProp-style, Hamilton et al. 2016)."""
    n = len(WORDS)
    nbrs = np.zeros((n, k), dtype=np.int32); wts = np.zeros((n, k), dtype=np.float32)
    for s in range(0, n, 2048):
        sims = VECS[s:s + 2048] @ VECS.T
        rows = sims.shape[0]
        sims[np.arange(rows), np.arange(s, s + rows)] = -1  # a word is not its own neighbour
        top = np.argpartition(-sims, k, axis=1)[:, :k]
        nbrs[s:s + 2048] = top
        wts[s:s + 2048] = np.take_along_axis(sims, top, axis=1)
    wts = np.maximum(wts, 0); wts /= wts.sum(1, keepdims=True) + 1e-9
    seeds = np.zeros(n, dtype=np.float32)
    for w in POS_SEEDS: seeds[IDX[w]] = 1
    for w in NEG_SEEDS: seeds[IDX[w]] = -1
    f = seeds.copy()
    for _ in range(iters):
        f = alpha * (wts * f[nbrs]).sum(1) + (1 - alpha) * seeds
    return f


# ---------- supervised: learn from human-rated words ----------
def knn_reg(Xtr, ytr, Xte, k=10):
    """Your idea: score = similarity-weighted average rating of the k nearest rated words."""
    out = np.empty(len(Xte))
    for s in range(0, len(Xte), 2048):
        sims = Xte[s:s + 2048] @ Xtr.T
        top = np.argpartition(-sims, k, axis=1)[:, :k]
        w = np.maximum(np.take_along_axis(sims, top, axis=1), 1e-6) ** 4
        out[s:s + 2048] = (w * ytr[top]).sum(1) / w.sum(1)
    return out


def ridge(Xtr, ytr, Xte):
    return Ridge(alpha=1.0).fit(Xtr, ytr).predict(Xte)


def mlp(Xtr, ytr, Xte):
    """Small feed-forward net, as in Buechel & Hahn 2018."""
    m = MLPRegressor(hidden_layer_sizes=(256, 128), alpha=1e-3, early_stopping=True,
                     max_iter=300, random_state=0)
    return np.clip(m.fit(Xtr, ytr).predict(Xte), -1, 1)


def blend(Xtr, ytr, Xte):
    """Average of the kNN and MLP scores."""
    return (knn_reg(Xtr, ytr, Xte) + mlp(Xtr, ytr, Xte)) / 2


SUPERVISED = {"kNN average (k=10)": knn_reg, "ridge (linear direction)": ridge,
              "MLP (Buechel & Hahn)": mlp, "blend: kNN + MLP": blend}


def cv(fn, gold, folds=10):
    words = [w for w in gold if w in IDX]
    X = VECS[[IDX[w] for w in words]]; y = np.array([gold[w] for w in words])
    pred = np.empty(len(y))
    for tr, te in KFold(folds, shuffle=True, random_state=0).split(X):
        pred[te] = fn(X[tr], y[tr], X[te])
    return metrics(pred, y)


if __name__ == "__main__":
    res = {}
    shared = [w for w in GOLD["warriner"] if w in GOLD["nrc_vad"]]
    res["human ceiling (Warriner vs NRC, shared words)"] = {
        "warriner": metrics([GOLD["nrc_vad"][w] for w in shared], [GOLD["warriner"][w] for w in shared])}
    print("human ceiling: Warriner vs NRC VAD on", len(shared), "shared words:",
          f"r={res['human ceiling (Warriner vs NRC, shared words)']['warriner']['r']:.3f}\n")

    seed_scores = {"seed axis (14 seeds)": seed_axis(), "SentProp (14 seeds)": sentprop()}
    for name, s in seed_scores.items():
        res[name] = {g: metrics([s[IDX[w]] for w in gold if w in IDX and w not in POS_SEEDS + NEG_SEEDS],
                                [gold[w] for w in gold if w in IDX and w not in POS_SEEDS + NEG_SEEDS])
                     for g, gold in GOLD.items()}
    for name, fn in SUPERVISED.items():
        res[name] = {g: cv(fn, gold) for g, gold in GOLD.items()}
        print("done", name)

    # out-of-list check: learn from Warriner + NRC, score VADER words neither of them has
    train = {**GOLD["nrc_vad"], **GOLD["warriner"]}
    test = [w for w in GOLD["vader"] if w in IDX and w not in train]
    Xtr = VECS[[IDX[w] for w in train]]; ytr = np.array(list(train.values()))
    Xte = VECS[[IDX[w] for w in test]]; yte = np.array([GOLD["vader"][w] for w in test])
    res["_unseen VADER words"] = {name: metrics(fn(Xtr, ytr, Xte), yte) for name, fn in SUPERVISED.items()}

    print(f"\n{'method':32} " + "  ".join(f"{g:>18}" for g in GOLD))
    for name, by in res.items():
        if name.startswith(("human", "_")):
            continue
        print(f"{name:32} " + "  ".join(f"r={by[g]['r']:.3f} sign={by[g]['sign_acc']:.0%}" for g in GOLD))
    print(f"\nunseen VADER words (n={len(test)}), trained on Warriner+NRC:")
    for name, m in res["_unseen VADER words"].items():
        print(f"  {name:30} r={m['r']:.3f} sign={m['sign_acc']:.0%}")
    (ROOT / "results_word_sentiment.json").write_text(json.dumps(res, indent=2))
