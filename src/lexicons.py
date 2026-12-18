"""Load the two POS word lists into one shape: {word: [tag, ...]} (Penn Treebank tags)."""
import json, re
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

def _split(tags):
    out = []
    for t in tags:
        for p in (t or "").split("|"):
            if p and p not in out:
                out.append(p)
    return out

def load_en_lexicon():
    text = (DATA / "en-lexicon" / "lexicon.ts").read_text(encoding="utf-8")
    body = text[text.index("{", text.index("const lexicon")): text.rindex("}") + 1]
    raw = json.loads(body)
    return {w: _split([t]) for w, t in raw.items()}

def load_brill():
    raw = json.loads((DATA / "brill.json").read_text(encoding="utf-8"))
    return {w: _split(t) for w, t in raw.items()}
