"""Turn every rated word (plus the SST-2 vocabulary) into a 384-number vector with all-MiniLM-L6-v2.
Saves data/embeddings/minilm.npz with `words` and unit-length `vecs`."""
import sys, time; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding
from word_ratings import ALL

ROOT = Path(__file__).resolve().parent.parent
words = set()
for name, load in ALL.items():
    r = load(); words |= set(r); print(f"{name}: {len(r):,} words")
for split in ("train.tsv", "dev.tsv"):
    for line in (ROOT / "data/sst2/SST-2" / split).read_text().splitlines()[1:]:
        words |= {w for w in line.rsplit("\t", 1)[0].split() if w.isalpha()}
words = sorted(words)
print(f"embedding {len(words):,} unique words ...")

model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2",
                      cache_dir=str(ROOT / "data" / "models"))
t0 = time.time()
vecs = np.array(list(model.embed(words, batch_size=512)), dtype=np.float32)
vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
out = ROOT / "data" / "embeddings"; out.mkdir(exist_ok=True)
np.savez_compressed(out / "minilm.npz", words=np.array(words), vecs=vecs)
print(f"done in {time.time() - t0:.0f}s -> {vecs.shape}")
