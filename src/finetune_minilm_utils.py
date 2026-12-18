"""Cut-point helpers shared by finetune_minilm.py and ensemble_teacher.py."""
import numpy as np

def scores(p, y, th=0.5, cuts=(0.2, 0.4, 0.6, 0.8)):
    b = (y > 0.6) | (y <= 0.4)
    return {"sst2": float(((p[b] > th) == (y[b] > 0.6)).mean()),
            "sst5": float((np.digitize(p, cuts) == np.digitize(y, [0.2, 0.4, 0.6, 0.8])).mean())}


def tune(p, y):
    """Cut points picked on validation: SST-2 threshold, then SST-5 cuts (coordinate search)."""
    b = (y > 0.6) | (y <= 0.4); g = np.linspace(0.3, 0.7, 81)
    th = g[np.argmax([((p[b] > t) == (y[b] > 0.6)).mean() for t in g])]
    cuts = [0.2, 0.4, 0.6, 0.8]; yc = np.digitize(y, cuts)
    for _ in range(3):
        for j in range(4):
            lo = cuts[j - 1] + 0.01 if j else 0.02; hi = cuts[j + 1] - 0.01 if j < 3 else 0.98
            c = np.linspace(lo, hi, 60)
            cuts[j] = float(c[np.argmax([(np.digitize(p, cuts[:j] + [v] + cuts[j + 1:]) == yc).mean() for v in c])])
    return float(th), cuts
