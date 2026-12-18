"""Embed every span (data/spans/spans.txt) with the same MiniLM model as the words, as whole phrases.

Writes data/spans/vecs.f16 (float16 memmap, [n_spans, 384], unit length) in chunks, so it can stop and resume:
data/spans/vecs.done holds how many rows are finished.
"""
import time
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parent.parent
T = (ROOT / "data/spans/spans.txt").read_text().split("\n")
N, CH = len(T), 20000
V = np.lib.format.open_memmap(ROOT / "data/spans/vecs.npy", mode="r+" if (ROOT / "data/spans/vecs.npy").exists() else "w+",
                              dtype=np.float16, shape=(N, 384))
done_f = ROOT / "data/spans/vecs.done"
start = int(done_f.read_text()) if done_f.exists() else 0
m = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", cache_dir=str(ROOT / "data/models"))
t0 = time.time()
for a in range(start, N, CH):
    b = min(N, a + CH)
    X = np.array(list(m.embed(T[a:b], batch_size=256)), dtype=np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    V[a:b] = X.astype(np.float16); V.flush(); done_f.write_text(str(b))
    rate = (b - start) / (time.time() - t0)
    print(f"{b:,}/{N:,} spans  ({rate:.0f}/s, ~{(N - b) / rate / 60:.0f} min left)", flush=True)
print("done")
