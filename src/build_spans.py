"""Every span of every Stanford Sentiment Treebank sentence, scored many ways from our word scores.

For a sentence of n tokens, spans are tokens[i:j] for every start i and end j (n(n+1)/2 of them): "My", "My name",
"My name is", ... then "name", "name is", ... Spans that start or end on punctuation are dropped (they repeat the span
without it). Identical spans from different sentences are stored once.

Each span gets these scores, built only from its scored words (punctuation is skipped; see score_tokens.py).
s = word score in -1..+1. "shifted" methods work on s+1 (0..2) because they break on negatives/zeros, then shift back.
  sum, mean, median, mode (most common band, as its centre value), min, max, range, midrange, count,
  product (shifted), geomean (shifted), harmean (shifted), wmean_strength (weights |s|), wmean_late (later words
  weigh more: 1, 2, 3...), cum_peak / cum_dip (highest / lowest point of the running sum), mov_last (average of the
  last 3 words), mov_peak / mov_dip (highest / lowest 3-word moving average)
Human score: Stanford's 0..1 phrase rating (dictionary) mapped to -1..+1, when the exact span is a rated phrase.

Output: data/spans/spans.txt (one span per line), data/spans/metrics.npy (float32 [n_spans, n_methods]),
        data/spans/info.json (method names, lengths, human scores, sentence ids)
"""
import sys, json, re, time; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/spans"; OUT.mkdir(exist_ok=True)
TS = json.loads((ROOT / "data/sst_full/token_scores.json").read_text())
DICT = dict(zip(*pq.read_table(ROOT / "data/sst_full/dictionary.parquet").to_pydict().values()))
METHODS = ["sum", "mean", "median", "mode", "min", "max", "range", "midrange", "count", "product", "geomean",
           "harmean", "wmean_strength", "wmean_late", "cum_peak", "cum_dip", "mov_last", "mov_peak", "mov_dip"]
BAND_EDGES = np.array([-0.5, -0.15, 0.15, 0.5]); BAND_MID = np.array([-0.75, -0.325, 0.0, 0.325, 0.75])

sentences = []
for split in ["train", "validation", "test"]:
    t = pq.read_table(ROOT / f"data/sst_full/{split}.parquet").to_pydict()
    sentences += [(split, tk.split("|"), lab) for tk, lab in zip(t["tokens"], t["label"])]


def scores_of(seq):
    """All methods for one span, from the scored words in order (seq: 1-D array of s)."""
    k = len(seq)
    if k == 0:
        return [np.nan] * len(METHODS)
    sh = seq + 1.0
    cs = np.cumsum(seq)
    w = np.abs(seq)
    pos = np.arange(1, k + 1)
    mv = np.convolve(seq, np.ones(3) / 3, "valid") if k >= 3 else np.array([seq.mean()])
    band = np.bincount(np.searchsorted(BAND_EDGES, seq), minlength=5)
    return [seq.sum(), seq.mean(), np.median(seq), BAND_MID[band.argmax()], seq.min(), seq.max(),
            seq.max() - seq.min(), (seq.max() + seq.min()) / 2, k,
            float(np.prod(sh)) - 1.0, float(np.exp(np.log(np.maximum(sh, 1e-6)).mean())) - 1.0,
            k / float((1.0 / np.maximum(sh, 1e-6)).sum()) - 1.0,
            float((w * seq).sum() / w.sum()) if w.sum() > 0 else 0.0, float((pos * seq).sum() / pos.sum()),
            cs.max(), cs.min(), seq[-3:].mean(), mv.max(), mv.min()]


t0 = time.time()
index, texts, rows, lens, sent_of = {}, [], [], [], []
for si, (split, toks, lab) in enumerate(sentences):
    low = [x.lower() for x in toks]
    sc = [TS.get(x) for x in low]
    punct = [v is None for v in sc]
    n = len(toks)
    for i in range(n):
        if punct[i]:
            continue
        for j in range(i + 1, n + 1):
            if punct[j - 1]:
                continue
            text = " ".join(toks[i:j])
            if text in index:
                continue
            index[text] = len(texts); texts.append(text)
            rows.append(scores_of(np.array([v for v in sc[i:j] if v is not None])))
            lens.append(j - i); sent_of.append(si)
    if si % 2000 == 0:
        print(f"  sentence {si:,}/{len(sentences):,}: {len(texts):,} spans so far ({time.time() - t0:.0f}s)", flush=True)

M = np.array(rows, dtype=np.float32)
human = [round(2 * DICT[t] - 1, 4) if t in DICT else None for t in texts]
np.save(OUT / "metrics.npy", M)
(OUT / "spans.txt").write_text("\n".join(texts))
json.dump({"methods": METHODS, "length": lens, "human": human, "sentence": sent_of,
           "sentences": [{"split": s, "text": " ".join(t), "human": round(2 * l - 1, 4)} for s, t, l in sentences]},
          open(OUT / "info.json", "w"))
print(f"{len(sentences):,} sentences -> {len(texts):,} unique spans "
      f"({sum(h is not None for h in human):,} with a Stanford human score) in {time.time() - t0:.0f}s")
