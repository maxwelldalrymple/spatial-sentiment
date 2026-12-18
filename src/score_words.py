"""Our word-sentiment scale: the bake-off winner (kNN + MLP blend), trained on every human rating we have.

Every word with an embedding gets a score from -1 (very negative) to +1 (very positive), plus a band.
Words a person rated keep the model score too, so the scale stays consistent.
Output: word_scores.csv (word, score, band, human score where one exists).
"""
import sys, csv; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from collections import defaultdict
import numpy as np
from word_sentiment_bakeoff import WORDS, VECS, IDX, GOLD, knn_reg, mlp, ROOT

BANDS = [(-0.5, "strong negative"), (-0.15, "negative"), (0.15, "neutral"), (0.5, "positive"), (9, "strong positive")]


def band(s):
    return next(name for edge, name in BANDS if s < edge)


pooled = defaultdict(list)
for gold in GOLD.values():
    for w, v in gold.items():
        if w in IDX:
            pooled[w].append(v)
human = {w: float(np.mean(v)) for w, v in pooled.items()}
train = list(human)
Xtr = VECS[[IDX[w] for w in train]]; ytr = np.array([human[w] for w in train])

# Rated words: their kNN score must skip the word itself (leave-one-out), or it would just copy the human score.
pos_in_train = {w: i for i, w in enumerate(train)}
knn_all = knn_reg(Xtr, ytr, VECS, k=10)
rated = np.array([i for i, w in enumerate(WORDS) if w in human])
sims = VECS[rated] @ Xtr.T
sims[np.arange(len(rated)), [pos_in_train[WORDS[i]] for i in rated]] = -1
top = np.argpartition(-sims, 10, axis=1)[:, :10]
wts = np.maximum(np.take_along_axis(sims, top, axis=1), 1e-6) ** 4
knn_all[rated] = (wts * ytr[top]).sum(1) / wts.sum(1)
mask = np.zeros(len(WORDS), bool); mask[rated] = True
scores = np.clip((knn_all + mlp(Xtr, ytr, VECS)) / 2, -1, 1)

with open(ROOT / "word_scores.csv", "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["word", "score", "band", "human_score"])
    for w, s in zip(WORDS, scores):
        wr.writerow([w, f"{s:+.3f}", band(s), f"{human[w]:+.3f}" if w in human else ""])

S = dict(zip(WORDS, scores))
print(f"scored {len(WORDS):,} words ({(~mask).sum():,} never rated by a person)")
for w in ["masterpiece", "excellent", "good", "fine", "okay", "movie", "mediocre", "bad", "terrible",
          "unwatchable", "bloated", "riveting", "overlong", "clunky", "heartfelt", "schmaltzy"]:
    if w in S:
        print(f"  {w:12} {S[w]:+.2f}  {band(S[w]):16} {'human ' + format(human[w], '+.2f') if w in human else '(no human rating)'}")
