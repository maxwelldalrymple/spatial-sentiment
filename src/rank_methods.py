"""Rank every span-scoring method against Stanford's human phrase scores (both on -1..+1).

Measures, on spans that have a human score and at least one scored word:
  r    Pearson correlation (does the method rise and fall with people's ratings, including strength)
  rho  Spearman correlation (same, by rank only: fair to methods on a different scale, like sum or count)
  acc3 3-way accuracy: negative (< -0.2) / neutral / positive (> 0.2), each method cut at its own best-matching
       thresholds (the 33rd/67th percentiles that reproduce the human split)
Also broken down by span length (words). Output: results_span_methods.json + printed table.
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
info = json.load(open(ROOT / "data/spans/info.json")); M = np.load(ROOT / "data/spans/metrics.npy")
meth = info["methods"]; L = np.array(info["length"])
H = np.array([np.nan if h is None else h for h in info["human"]], dtype=np.float64)
ok = ~np.isnan(H) & ~np.isnan(M[:, 0])
print(f"{len(M):,} unique spans; {ok.sum():,} have a human score and at least one scored word")


def three(y, cuts):
    return np.digitize(y, cuts)


hc = three(H[ok], [-0.2, 0.2]); share = np.bincount(hc, minlength=3) / len(hc)


def evaluate(mask):
    h = H[mask]; out = {}
    hcl = three(h, [-0.2, 0.2]); sh = np.bincount(hcl, minlength=3) / max(len(hcl), 1)
    for k, m in enumerate(meth):
        x = M[mask, k].astype(np.float64)
        if np.std(x) == 0 or len(x) < 30:
            out[m] = None; continue
        cuts = np.quantile(x, [sh[0], sh[0] + sh[1]])
        out[m] = {"r": float(np.corrcoef(x, h)[0, 1]), "rho": float(spearmanr(x, h).statistic),
                  "acc3": float((three(x, cuts) == hcl).mean())}
    return out


res = {"all": evaluate(ok), "n": int(ok.sum()), "by_length": {}}
buckets = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 15), (16, 99)]
for a, b in buckets:
    msk = ok & (L >= a) & (L <= b)
    res["by_length"][f"{a}-{b}"] = {"n": int(msk.sum()), "methods": evaluate(msk)}
json.dump(res, open(ROOT / "results_span_methods.json", "w"), indent=1)

order = sorted([m for m in meth if res["all"][m]], key=lambda m: -res["all"][m]["rho"])
print(f"\n{'method':16} {'rho':>6} {'r':>6} {'acc3':>6}   rho by length " + " ".join(f"{a}-{b}".rjust(6) for a, b in buckets))
for m in order:
    a = res["all"][m]
    bl = " ".join((f"{res['by_length'][f'{x}-{y}']['methods'][m]['rho']:+.2f}" if res['by_length'][f'{x}-{y}']['methods'].get(m) else "   -  ").rjust(6) for x, y in buckets)
    print(f"{m:16} {a['rho']:+.3f} {a['r']:+.3f} {a['acc3']:.3f}   {'':13} {bl}")
print("\nspans per length bucket:", {k: v["n"] for k, v in res["by_length"].items()})
