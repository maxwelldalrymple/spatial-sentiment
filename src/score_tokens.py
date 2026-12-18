"""Give every token in the Stanford Sentiment Treebank sentences a word score on our -1..+1 scale.

- In our 52.9k-word list (word_scores.csv): use that score.
- Punctuation and treebank brackets (-LRB- etc.): no score; they are skipped by every aggregation.
- Anything else (names like Rosalind, numbers, rare words): embed it with the same MiniLM model and score it with
  the same kNN + MLP blend trained on every human word rating (so the scale matches).
- n't -> not, 're -> are, 've -> have, 'll -> will, 'm -> am, 'd -> would; 's is left as its own token.
Output: data/sst_full/token_scores.json  {token_lowercase: score or null}
"""
import sys, csv, json, re; sys.path.insert(0, __file__.rsplit("/", 1)[0])
import numpy as np
import pyarrow.parquet as pq
from word_sentiment_bakeoff import IDX, VECS, GOLD, knn_reg, mlp, ROOT
from collections import defaultdict

CONTRACT = {"n't": "not", "'re": "are", "'ve": "have", "'ll": "will", "'m": "am", "'d": "would"}
SKIP = re.compile(r"^(?:[^\w]+|-[lr][rcs]b-)$", re.I)       # pure punctuation, -LRB- -RRB- ...

S = {r["word"]: float(r["score"]) for r in csv.DictReader(open(ROOT / "word_scores.csv"))}
toks = set()
for split in ["train", "validation", "test"]:
    for t in pq.read_table(ROOT / f"data/sst_full/{split}.parquet").column("tokens").to_pylist():
        toks.update(x.lower() for x in t.split("|"))


def norm(t):
    return CONTRACT.get(t, t)


out, unknown = {}, []
for t in sorted(toks):
    w = norm(t)
    if SKIP.match(t):
        out[t] = None
    elif w in S:
        out[t] = S[w]
    else:
        unknown.append(t)

# score unknown tokens with the same blend model
pooled = defaultdict(list)
for gold in GOLD.values():
    for w, v in gold.items():
        if w in IDX:
            pooled[w].append(v)
train = list(pooled)
Xtr = VECS[[IDX[w] for w in train]]; ytr = np.array([np.mean(pooled[w]) for w in train])
from fastembed import TextEmbedding
model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", cache_dir=str(ROOT / "data" / "models"))
U = np.array(list(model.embed(unknown, batch_size=512)), dtype=np.float32)
U /= np.linalg.norm(U, axis=1, keepdims=True)
su = np.clip((knn_reg(Xtr, ytr, U, k=10) + mlp(Xtr, ytr, U)) / 2, -1, 1)
for t, s in zip(unknown, su):
    out[t] = round(float(s), 4)

json.dump(out, open(ROOT / "data/sst_full/token_scores.json", "w"))
n_skip = sum(v is None for v in out.values())
print(f"{len(out):,} distinct tokens: {len(out) - n_skip - len(unknown):,} from our list, "
      f"{len(unknown):,} scored by the model, {n_skip:,} punctuation (skipped)")
for t in ["rosalind", "n't", "spielberg", "2002", "unwatchable", "schwarzenegger", "lol"]:
    print(f"  {t:15} {out.get(t)}")
