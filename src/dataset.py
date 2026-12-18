"""Which dataset the map scripts build. SET=words (default) | phrases | both  (environment variable).

words   : the 52,901 single words (viz/ ... as before)
phrases : 120,000 Stanford phrases (sample of the 1.95 million spans), score = position-in-space score
both    : words + those phrases in one space
Inputs for phrases/both come from make_sets.py: data/sets/<set>/vecs.npz (texts, unit vectors) + scores.json.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SET = os.environ.get("SET", "words")
IS_WORDS = SET == "words"
VIZ = ROOT / "viz" if IS_WORDS else ROOT / f"viz/sets/{SET}"
CACHE = ROOT / "data/embeddings" if IS_WORDS else ROOT / f"data/sets/{SET}"
VECS = ROOT / "data/embeddings/minilm.npz" if IS_WORDS else CACHE / "vecs.npz"
VIZ.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
LABEL_MAX = 10 if IS_WORDS else 30          # longest text used as a bubble / clump label
