"""Group the 3D word map into bubbles for the zoomed-out view.

K-means on the 3D t-SNE positions, so each bubble is one region of the map. Each bubble gets:
centre, radius (85th percentile of member distances), word count, average sentiment, and a label made of
its most typical common words (people-rated words closest to the bubble's average meaning in 384-D).
Output: viz/clusters.json + viz/cluster_of.bin (uint8 bubble id per word, same order as data.json).
"""
import json
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans

import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from dataset import ROOT, VIZ, VECS, LABEL_MAX
K = 60
D = json.loads((VIZ / "data.json").read_text())
xyz = np.array(D["xyz"]).reshape(-1, 3)
score = np.array(D["score"]); rated = np.array([h is not None for h in D["human"]])
V = np.load(VECS)["vecs"]
words = D["words"]

km = KMeans(K, n_init=4, random_state=0).fit(xyz)
lab = km.labels_
clusters = []
for c in range(K):
    m = np.where(lab == c)[0]
    centre = xyz[m].mean(0)
    radius = float(np.percentile(np.linalg.norm(xyz[m] - centre, axis=1), 85))
    mean_vec = V[m].mean(0); mean_vec /= np.linalg.norm(mean_vec)
    pool = m[rated[m] & (np.char.str_len(np.array(words)[m]) <= LABEL_MAX)] if rated[m].sum() >= 3 else m
    typical = pool[np.argsort(-(V[pool] @ mean_vec))[:3]]
    clusters.append({"c": [round(float(v), 4) for v in centre], "r": round(radius, 4), "n": int(len(m)),
                     "s": round(float(score[m].mean()), 3), "label": [words[i] for i in typical]})
    print(f"{c:2} n={len(m):6} avg={score[m].mean():+.2f}  {' · '.join(words[i] for i in typical)}")

lab.astype(np.uint8).tofile(VIZ / "cluster_of.bin")
(VIZ / "clusters.json").write_text(json.dumps(clusters))
