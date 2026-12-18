"""Evidence files for writing macro-clump notes (theme, why the micro clumps are related, message).
SET=phrases|both python src/make_macro_inputs.py  ->  data/sets/<set>/macro_notes/input_<mode>.json + sig_<mode>.json
sig = sorted member micro-clump ids: build_layouts.py attaches a note only while its macro still has those members.
"""
import json, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from dataset import VIZ, CACHE, VECS, IS_WORDS

D = json.loads((VIZ / "data.json").read_text()); LAY = json.loads((VIZ / "layouts.json").read_text())
V = np.load(VECS)["vecs"].astype(np.float32); T = D["words"]; S = np.array(D["score"])
H = np.array([h is not None for h in D["human"]]); G = V.mean(0)
out = CACHE / "macro_notes"; out.mkdir(exist_ok=True)
for mode in LAY["modes"]:
    of = np.array(LAY["clumpOf"][mode]); clumps = LAY["clumps"][mode]; res, sigs = [], []
    for g, M in enumerate(LAY["macros"][mode]):
        ks = M[7]["members"]; m = np.where(np.isin(of, ks))[0]
        mv = V[m].mean(0); mv /= np.linalg.norm(mv)
        typical = [T[i] for i in m[np.argsort(-(V[m] @ mv))[:25]]]
        pool = m[H[m]] if H[m].sum() >= 20 else m
        dist = [T[i] for i in pool[np.argsort(-(V[pool] @ (mv - G)))[:20]]]
        sc = S[m]
        res.append({"id": g, "n_items": int(len(m)), "avg_sentiment": round(float(sc.mean()), 2),
                    "share_negative": round(float((sc < -0.15).mean()), 2), "share_positive": round(float((sc > 0.15).mean()), 2),
                    "typical_items": typical, "distinctive_items": dist,
                    "micro_clumps": [{"kind": clumps[k][7]["kind"], "size": clumps[k][3], "avg": clumps[k][4],
                                      "items": clumps[k][7]["words"][:10]} for k in ks[:10]]})
        sigs.append(sorted(ks))
    (out / f"input_{mode}.json").write_text(json.dumps(res, indent=1)); (out / f"sig_{mode}.json").write_text(json.dumps(sigs))
    print(mode, len(res))
