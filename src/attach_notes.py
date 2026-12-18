"""Attach written macro notes to an already-built layouts.json (same rule as build_layouts.py: a note attaches
only while its macro still has the member micro clumps it was written for). Saves rebuilding all layouts.
SET=phrases|both python src/attach_notes.py
"""
import json, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from dataset import ROOT, VIZ, CACHE, IS_WORDS

f = VIZ / "layouts.json"; L = json.loads(f.read_text())
nd = ROOT / "data/macro_notes" if IS_WORDS else CACHE / "macro_notes"
for name in L["modes"]:
    nf, sf = nd / f"notes_{name}.json", nd / f"sig_{name}.json"
    if not (nf.exists() and sf.exists()):
        print(f"{name}: no notes"); continue
    by_sig = {tuple(sg): nt for sg, nt in zip(json.loads(sf.read_text()), json.loads(nf.read_text()))}
    hit = 0
    for M in L["macros"][name]:
        nt = by_sig.get(tuple(sorted(M[7]["members"])))
        if nt:
            M[7]["note"] = {k: nt[k] for k in ("name", "theme", "why_related", "message")}; hit += 1
    print(f"{name}: notes attached to {hit}/{len(L['macros'][name])}")
f.write_text(json.dumps(L, separators=(",", ":")))
