"""3D map of the word embedding space for the viewer in viz/.

384 numbers per word -> PCA to 50 -> t-SNE to 3D (words near each other in 3D were near in 384D).
Also stores each word's sentiment score and its 50 true nearest neighbours (measured in the full 384D space,
because the 3D squash bends distances).
Output: viz/data.json (words, 3D positions, scores) + viz/nbrs.bin (uint16, 50 neighbours per word, nearest first)
        + viz/nbrs_sim.bin (uint8, cosine similarity x 255 for each of those neighbours)
Run with --neighbours-only to redo only the neighbours and keep the existing 3D layout.
"""
import csv, json, sys, time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from dataset import ROOT, SET, IS_WORDS, VIZ, CACHE, VECS
E = np.load(VECS)
words, V = list(E["words"]), E["vecs"]
score, human = {}, {}
if IS_WORDS:
    with open(ROOT / "word_scores.csv") as f:
        for row in csv.DictReader(f):
            score[row["word"]] = float(row["score"])
            if row["human_score"]:
                human[row["word"]] = float(row["human_score"])
    sc_list = [score[w] for w in words]; hu_list = [human.get(w) for w in words]
else:
    S = json.loads((CACHE / "scores.json").read_text()); sc_list, hu_list = S["score"], S["human"]
out = VIZ
if "--neighbours-only" in sys.argv:
    XYZ = np.array(json.loads((out / "data.json").read_text())["xyz"]).reshape(-1, 3)
else:
    t0 = time.time()
    if IS_WORDS:
        X50 = PCA(50, random_state=0).fit_transform(V)
        XYZ = TSNE(3, init="pca", perplexity=30, random_state=0, n_jobs=-1).fit_transform(X50)
        XYZ -= XYZ.mean(0); XYZ /= np.abs(XYZ).max()
        print(f"t-SNE done in {time.time() - t0:.0f}s")
    else:   # 120k+ points: t-SNE is too slow, so the base layout is UMAP (cached; build_layouts reuses it)
        import umap
        f = CACHE / "umap3.npy"
        U = np.load(f) if f.exists() else umap.UMAP(n_components=3, n_neighbors=30, min_dist=0.1, metric="cosine", random_state=0).fit_transform(V)
        np.save(f, U); XYZ = U - np.median(U, 0); XYZ /= np.percentile(np.abs(XYZ), 98)
        print(f"UMAP done in {time.time() - t0:.0f}s")

NBR_T = np.uint16 if len(V) < 65536 else np.uint32   # neighbour ids: uint16 for words, uint32 for big sets
K = 50
nbrs = np.zeros((len(V), K), dtype=np.int32)
nsim = np.zeros((len(V), K), dtype=np.float32)
for s in range(0, len(V), 2048):
    sims = V[s:s + 2048] @ V.T
    sims[np.arange(sims.shape[0]), np.arange(s, s + sims.shape[0])] = -2
    top = np.argpartition(-sims, K, axis=1)[:, :K]
    order = np.argsort(-np.take_along_axis(sims, top, axis=1), axis=1)
    nbrs[s:s + 2048] = np.take_along_axis(top, order, axis=1)
    nsim[s:s + 2048] = np.take_along_axis(sims, nbrs[s:s + 2048], axis=1)

nbrs.astype(NBR_T).tofile(out / "nbrs.bin")
# connection strength = cosine similarity in 384-D, stored 0..1 as uint8 (value / 255)
np.clip(np.round(nsim * 255), 0, 255).astype(np.uint8).tofile(out / "nbrs_sim.bin")
(out / "data.json").write_text(json.dumps({
    "words": words,
    "xyz": [round(float(v), 4) for v in XYZ.ravel()],
    "score": [round(float(s), 3) for s in sc_list],
    "human": [None if h is None else round(float(h), 3) for h in hu_list],
    "k": K, "set": SET, "base": "tsne" if IS_WORDS else "umap", "nbr": "u16" if NBR_T == np.uint16 else "u32",
}, separators=(",", ":")))
print(f"wrote {out / 'data.json'} ({(out / 'data.json').stat().st_size / 1e6:.1f} MB)")
