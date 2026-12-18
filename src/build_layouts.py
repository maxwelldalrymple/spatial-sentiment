"""Extra 3D layouts for the viewer's mode buttons. All modes keep the same words, bubbles and neighbours.

- tsne : from build_3d_map.py (keeps close neighbours close; fills an even ball)
- pca  : the 3 strongest straight-line directions of the 384-D space, unwarped (true shape, but they
         hold only ~7% of the variation, so it is a fuzzy cloud)
- axes : meaning axes. x = sentiment score (-1 left .. +1 right), y and z = the 2 strongest PCA directions
- umap : (only if umap-learn is installed) keeps neighbours AND more of the big picture: clumps, arms, gaps
- landscape : UMAP flattened to 2D, height = sentiment score (hills positive, valleys negative)
- pos  : part-of-speech floors (nouns, verbs, adjectives, adverbs, other; most likely tag from en-lexicon), spread by meaning
- web  : force layout: springs pull each word toward its 10 nearest neighbours, random pairs push apart
- pacmap : (only if pacmap is installed) PaCMAP, keeps local and global structure
Expensive layouts are cached in data/embeddings/*.npy (delete a file to recompute it).

Each layout is scaled into roughly [-1, 1] and gets its own 60 bubbles (k-means on that layout's 3D positions;
t-SNE keeps the groups from build_clusters.py). Output: viz/layouts.json
"""
import json, sys, time
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from dataset import ROOT, SET, IS_WORDS, VIZ, CACHE, VECS, LABEL_MAX
D = json.loads((VIZ / "data.json").read_text())
V = np.load(VECS)["vecs"]
BASE = D.get("base", "tsne")                 # the layout data.json / cluster_of.bin were made from
NOUN = "words" if SET == "words" else "phrases" if SET == "phrases" else "items"
SCALEN = len(V) / 52901                       # clump size settings grow with the set, so clump counts stay similar
score = np.array(D["score"])
lab = np.fromfile(VIZ / "cluster_of.bin", dtype=np.uint8)
K = lab.max() + 1

layouts = {"tsne": np.array(D["xyz"]).reshape(-1, 3)} if IS_WORDS else {}

pcs = PCA(3, random_state=0).fit_transform(V)
pca = pcs - pcs.mean(0)
layouts["pca"] = pca / np.abs(pca).max() * 1.0  # one scale for all axes: keeps the true proportions

axes = np.zeros_like(pca)
axes[:, 0] = score / np.abs(score).max()
axes[:, 1:] = pcs[:, :2] / np.abs(pcs[:, :2]).max(0)  # each meaning axis to [-1, 1]
layouts["axes"] = axes

POSNAME = None
cache = CACHE / "umap3.npy"
try:
    if cache.exists():
        U = np.load(cache)
    else:
        import umap  # optional
        t0 = time.time()
        U = umap.UMAP(n_components=3, n_neighbors=30, min_dist=0.1, metric="cosine", random_state=0).fit_transform(V)
        np.save(cache, U)
        print(f"UMAP done in {time.time() - t0:.0f}s")
    U = U - np.median(U, 0)
    # scale by the bulk (98th percentile), not the farthest island, so the main body fills the view
    layouts["umap"] = U / np.percentile(np.abs(U), 98)
except ImportError:
    print("umap-learn not installed: skipping UMAP mode")

guides = {"axes": {"segs": [-1, -1.05, 0, 1, -1.05, 0],
                   "labels": [[-1.08, -1.05, 0, "← negative", "#e0453a"], [1.08, -1.05, 0, "positive →", "#2fbf71"]]}}


def cached(name, make):
    f = CACHE / f"{name}.npy"
    if f.exists():
        return np.load(f)
    t0 = time.time(); X = make(); np.save(f, X); print(f"{name} done in {time.time() - t0:.0f}s")
    return X


def bulk_scale(X):
    X = X - np.median(X, 0)
    return X / np.percentile(np.abs(X), 98)


def square(y, r=1.05):
    c = [(-r, -r), (r, -r), (r, r), (-r, r), (-r, -r)]
    return [v for (x0, z0), (x1, z1) in zip(c, c[1:]) for v in (x0, y, z0, x1, y, z1)]


try:
    import umap
    U2 = bulk_scale(cached("umap2", lambda: umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.1, metric="cosine",
                                                       random_state=0).fit_transform(V)))
    # --- sentiment landscape: flat meaning map, height = sentiment (hills positive, valleys negative)
    land = np.zeros((len(V), 3)); land[:, 0] = U2[:, 0]; land[:, 2] = U2[:, 1]; land[:, 1] = score * 0.8
    layouts["landscape"] = land
    grid = []
    for t in np.linspace(-1, 1, 9):
        grid += [-1, 0, t, 1, 0, t, t, 0, -1, t, 0, 1]
    guides["landscape"] = {"segs": grid, "labels": [[-1.15, 0.75, -1.15, "↑ positive", "#2fbf71"],
                                                    [-1.15, 0, -1.15, "neutral (0)", "#8b92a5"],
                                                    [-1.15, -0.75, -1.15, "↓ negative", "#e0453a"]]}

    # --- part-of-speech floors: each word on the floor of its most likely tag, spread by meaning
    sys.path.insert(0, str(ROOT / "src"))
    from lexicons import load_en_lexicon
    from hmm_tagger import guess_tags
    lex = load_en_lexicon()
    floors = [("nouns", "NN"), ("verbs", "VB"), ("adjectives", "JJ"), ("adverbs", "RB"), ("other", "")]
    ys = np.linspace(-0.9, 0.9, len(floors))

    def floor_of(w):
        tags = lex.get(w) or lex.get(w.capitalize()) or guess_tags(w)
        for k, (_, pre) in enumerate(floors[:-1]):
            if tags[0].startswith(pre):
                return k
        return len(floors) - 1
    fl = np.array([floor_of(w.split()[-1].lower() if " " in w else w) for w in D["words"]])
    POSNAME = np.array([floors[k][0] for k in fl])
    pos = np.zeros((len(V), 3)); pos[:, 0] = U2[:, 0]; pos[:, 2] = U2[:, 1]; pos[:, 1] = ys[fl]
    layouts["pos"] = pos
    segs, labels = [], []
    for k, (name, _) in enumerate(floors):
        m = fl == k
        segs += square(float(ys[k]))
        labels.append([0, float(ys[k]), 1.1,
                       f"{name} · {m.sum():,} {NOUN} · avg {score[m].mean():+.2f} · strength {np.abs(score[m]).mean():.2f}", "#cfd4e2"])
        print(f"  {name:10} n={m.sum():6,}  avg score {score[m].mean():+.3f}  avg |score| {np.abs(score[m]).mean():.3f}")
    guides["pos"] = {"segs": segs, "labels": labels}
except ImportError:
    print("umap-learn not installed: skipping landscape and part-of-speech modes")

# --- connection web: springs pull each word toward its 10 nearest neighbours (stronger = shorter spring),
#     random pairs push apart. Starts from UMAP (or t-SNE) and settles.
def web_layout(init, iters=400, seed=0):
    rng = np.random.default_rng(seed)
    nb = np.fromfile(VIZ / "nbrs.bin", dtype=np.uint16 if D.get("nbr", "u16") == "u16" else np.uint32).reshape(-1, 50)[:, :10].astype(np.int64)
    sm = np.fromfile(VIZ / "nbrs_sim.bin", dtype=np.uint8).reshape(-1, 50)[:, :10] / 255.0
    n = len(init); src = np.repeat(np.arange(n), 10); dst = nb.ravel(); w = sm.ravel()
    rest = 0.005 + 0.02 * (1 - w)                      # stronger connection = shorter spring
    X = init.copy() * 1.0
    for it in range(iters):
        lr = 0.5 * (1 - it / iters) + 0.02
        d = X[dst] - X[src]; dist = np.linalg.norm(d, axis=1) + 1e-6
        f = (w * (dist - rest) / dist)[:, None] * d     # spring force on src toward dst
        F = np.stack([np.bincount(src, f[:, k], n) - np.bincount(dst, f[:, k], n) for k in range(3)], 1)
        # repulsion from 5 random words each
        rs = np.repeat(np.arange(n), 5); rd = rng.integers(0, n, n * 5)
        d2 = X[rs] - X[rd]; q = (d2 * d2).sum(1) + 1e-3
        g = (0.0002 / q)[:, None] * d2
        F += np.stack([np.bincount(rs, g[:, k], n) for k in range(3)], 1)
        F -= 0.02 * X                                   # weak pull to the centre: stray groups can't drift off
        step = np.clip(F * lr, -0.05, 0.05)
        X += step
    return X


base = layouts.get("umap", layouts.get("tsne"))
W = bulk_scale(cached("web3", lambda: web_layout(base)))
# word families that only link to each other (absorb, absorbed, absorbency...) form islands the push-apart force
# drives far off; squash distance beyond r=1.2 (log) so they stay visible islands near the main web
rw = np.linalg.norm(W, axis=1, keepdims=True)
layouts["web"] = np.where(rw > 1.2, W / rw * (1.2 + 0.3 * np.log1p(rw - 1.2)), W)

# --- PaCMAP: keeps local and global structure, often cleaner separated regions
try:
    import pacmap
    layouts["pacmap"] = bulk_scale(cached("pacmap3", lambda: pacmap.PaCMAP(n_components=3, n_neighbors=10,
                                                                           random_state=0).fit_transform(V)))
except ImportError:
    print("pacmap not installed: skipping PaCMAP mode")

from sklearn.cluster import KMeans
words = D["words"]; rated = np.array([h is not None for h in D["human"]])
short = np.char.str_len(np.array(words)) <= LABEL_MAX


def bubbles_for(X, lab):
    """Centre, size, count, average sentiment and a 3-word label for each bubble."""
    out = []
    for c in range(lab.max() + 1):
        m = np.where(lab == c)[0]
        ctr = X[m].mean(0)
        mean_vec = V[m].mean(0); mean_vec /= np.linalg.norm(mean_vec)
        pool = m[rated[m] & short[m]] if (rated[m] & short[m]).sum() >= 3 else m
        typical = pool[np.argsort(-(V[pool] @ mean_vec))[:3]]
        out.append({"c": [round(float(v), 4) for v in ctr],
                    "r": round(float(np.percentile(np.linalg.norm(X[m] - ctr, axis=1), 85)), 4),
                    "n": int(len(m)), "s": round(float(score[m].mean()), 3), "label": [words[i] for i in typical]})
    return out


from sklearn.cluster import HDBSCAN


from collections import Counter
WORDS = np.array(words)


def best_piece(ws, where):
    """Longest shared piece (start / end / anywhere) held by at least half the words: (piece, share)."""
    best = ("", 0.0)
    for k in range(3, 9):
        cnt = Counter()
        for w in ws:
            if len(w) < k:
                continue
            if where == "start":
                cnt[w[:k]] += 1
            elif where == "end":
                cnt[w[-k:]] += 1
            else:
                cnt.update({w[i:i + k] for i in range(len(w) - k + 1)})
        if not cnt:
            break
        piece, n = cnt.most_common(1)[0]
        if n / len(ws) >= 0.5:
            best = (piece, n / len(ws))
    return best


def describe(m, mv):
    """What a clump is and why it forms. Returns {kind, title, why, facts, words}."""
    ws = [words[i] for i in m]; n = len(m); sc = score[m]
    single = [w for w in ws if " " not in w]
    if len(single) < 0.8 * n:
        ws = []                                              # phrases: no shared-spelling analysis
    tight = float((V[m] @ mv).mean())                       # avg similarity of members to their centre (384-D)
    pre, pre_s = best_piece(ws, "start") if ws else ("", 0.0); suf, suf_s = best_piece(ws, "end") if ws else ("", 0.0)
    sub, sub_s = best_piece(ws, "any") if ws else ("", 0.0)
    pos_note = ""
    if POSNAME is not None:
        pn, pc = Counter(POSNAME[m]).most_common(1)[0]
        if pc / n >= 0.7:
            pos_note = f"mostly {pn} ({pc / n:.0%})"
    neg, posi = (sc < -0.15).mean(), (sc > 0.15).mean()
    mood = ("negative" if neg >= 0.75 else "positive" if posi >= 0.75 else
            "mostly negative" if neg >= 0.55 else "mostly positive" if posi >= 0.55 else "mixed or neutral")
    order = m[np.argsort(-(V[m] @ mv))]
    facts = [f"{n} {NOUN}", f"meaning tightness {tight:.2f} (similarity of each word to the group's centre; 0.4 is loose, 0.7+ very tight)",
             f"sentiment avg {sc.mean():+.2f}, {mood}"] + ([pos_note.replace("mostly", "mostly ending in") if not IS_WORDS else pos_note] if pos_note else [])
    # partial shared spelling (under the 60% "family" bar) is still worth saying, honestly
    part = max([(pre_s, pre), (sub_s, sub)] if len(sub) >= 4 else [(pre_s, pre)])
    spell = (f"About {part[0]:.0%} share the piece “{part[1]}”, which pulls those together, but the wider link is "
             if part[0] >= 0.3 and len(part[1]) >= 3 else "These words share little spelling; the link is " if ws else "The link is ")
    piece = None
    if pre_s >= 0.6 and len(pre) >= len(sub) - 1:
        piece, share, kind = pre, pre_s, "start"
    elif suf_s >= 0.6 and len(suf) >= 3:
        piece, share, kind = suf, suf_s, "end"
    elif sub_s >= 0.6 and len(sub) >= 4:
        piece, share, kind = sub, sub_s, "any"
    if piece and kind == "end":
        title = f"Words ending in “-{piece}”"
        why = (f"{share:.0%} of these words end in “-{piece}”. The model reads words as pieces, and a shared ending usually means "
               f"the same job in a sentence ({pos_note or 'same word type'}), so these sit together even across different topics.")
        k = "ending"
    elif piece:
        title = f"Spelling family around “{piece}”"
        where = "start with" if kind == "start" else "contain"
        why = (f"{share:.0%} of these words {where} “{piece}”. The model (MiniLM) splits rare words into sub-word pieces, so words "
               f"built from the same piece get similar vectors and land together"
               + (", even where the meanings drift apart." if tight < 0.55 else ", and here the meanings are related too."))
        k = "spelling"
    elif abs(sc.mean()) >= 0.35 and max(neg, posi) >= 0.75:
        title = f"{'Negative' if sc.mean() < 0 else 'Positive'} feelings: " + ", ".join(words[i] for i in order[:3])
        why = (spell + f"the same strong {'negative' if sc.mean() < 0 else 'positive'} tone (avg {sc.mean():+.2f}). "
               "The model places words used in similar emotional contexts close together.")
        k = "feeling"
    else:
        title = "Shared meaning: " + ", ".join(words[i] for i in order[:3])
        why = (spell + f"meaning: these {NOUN} are used in similar contexts, so the model gives them similar vectors "
               f"(tightness {tight:.2f})" + (f"; they are {pos_note}." if pos_note else "."))
        k = "meaning"
    return {"kind": k, "title": title, "why": why, "facts": facts, "words": [words[i] for i in order[:18]]}


def ellipsoid(P, sd=2.0):
    ev, vec = np.linalg.eigh(np.cov(P.T))
    return [round(float(v), 4) for v in (vec * np.maximum(sd * np.sqrt(np.maximum(ev, 0)), 0.008)).T.ravel()]


KIND_NAME = {"spelling": "spelling families", "ending": "shared-ending groups", "feeling": "feeling groups",
             "meaning": "meaning groups"}


def macros_for(X, clumps, clab, n_macro=30):
    """Macro clumps: neighbouring micro clumps merged (Ward clustering of their centres, weighted by size).
    Each: [x, y, z, words, avg score, title, ellipsoid, {kind, title, why, facts, members}]"""
    from sklearn.cluster import AgglomerativeClustering
    C = np.array([c[:3] for c in clumps])
    ml = AgglomerativeClustering(n_clusters=min(n_macro, len(C)), linkage="ward").fit_predict(C)
    res, of = [], np.full(len(clumps), -1)
    for g in range(ml.max() + 1):
        ks = np.where(ml == g)[0]; of[ks] = g
        m = np.where(np.isin(clab, ks))[0]
        mv = V[m].mean(0); mv /= np.linalg.norm(mv)
        typical = m[np.argsort(-(V[m] @ mv))[:3]]
        sc = score[m]; tight = float((V[m] @ mv).mean())
        kinds = Counter(clumps[k][7]["kind"] for k in ks)
        top_kind, top_n = kinds.most_common(1)[0]
        mix = ", ".join(f"{n} {KIND_NAME[k]}" for k, n in kinds.most_common())
        neg, posi = (sc < -0.15).mean(), (sc > 0.15).mean()
        lean = ("leans negative" if neg > posi + 0.15 else "leans positive" if posi > neg + 0.15 else "is mixed in tone")
        title = " · ".join(words[i] for i in typical)
        why = (f"{len(ks)} micro clumps sit next to each other here. The layout puts clumps side by side when their words are "
               f"related, so this region is a neighbourhood of related topics rather than one tight group "
               f"(tightness {tight:.2f}, looser than a single clump). It is mostly {KIND_NAME[top_kind]} "
               f"({top_n} of {len(ks)}), and overall it {lean} (avg {sc.mean():+.2f}).")
        if POSNAME is not None:
            pn, pc = Counter(POSNAME[m]).most_common(1)[0]
            if pc / len(m) >= 0.6:
                why += f" Most {NOUN} {'are' if IS_WORDS else 'end in'} {pn} ({pc / len(m):.0%})."
        members = sorted(ks.tolist(), key=lambda k: -clumps[k][3])
        res.append([*(round(float(v), 4) for v in X[m].mean(0)), int(len(m)), round(float(sc.mean()), 3), title,
                    ellipsoid(X[m], 1.6),
                    {"kind": top_kind, "title": title, "why": why,
                     "facts": [f"{len(ks)} micro clumps, {len(m):,} {NOUN}", f"clump types: {mix}",
                               f"meaning tightness {tight:.2f}", f"sentiment avg {sc.mean():+.2f}"],
                     "members": members}])
    return res


def clumps_for(X):
    """Small dense pockets in this layout (HDBSCAN, finest 'leaf' level).
    Each: [x, y, z, size, avg score, '3 · words', 9 numbers = ellipsoid axes (3 columns, each = direction * radius)].
    The ellipsoid follows the clump's own shape (covariance), radius 2 standard deviations, floor 0.008."""
    lab = HDBSCAN(min_cluster_size=max(12, round(12 * SCALEN)), min_samples=max(6, round(6 * SCALEN)),
                  cluster_selection_method="leaf").fit_predict(X)
    res = []
    for c in range(lab.max() + 1):
        m = np.where(lab == c)[0]
        mv = V[m].mean(0); mv /= np.linalg.norm(mv)
        typical = m[np.argsort(-(V[m] @ mv))[:3]]
        ev, vec = np.linalg.eigh(np.cov(X[m].T))
        axes = vec * np.maximum(2 * np.sqrt(np.maximum(ev, 0)), 0.008)
        res.append([*(round(float(v), 4) for v in X[m].mean(0)), int(len(m)), round(float(score[m].mean()), 3),
                    " · ".join(words[i] for i in typical), [round(float(v), 4) for v in axes.T.ravel()],
                    describe(m, mv)])
    return res, lab


out = {"modes": list(layouts), "xyz": {}, "clusters": {}, "guides": guides, "clumps": {}, "clumpOf": {}, "macros": {}}
for name, X in layouts.items():
    out["xyz"][name] = [round(float(v), 4) for v in X.ravel()]
    # each layout gets its own bubbles (k-means on its own 3D positions), so bubbles are real regions of that view
    lab_m = lab if name == BASE else KMeans(K, n_init=4, random_state=0).fit(X).labels_.astype(np.uint8)
    out["clusters"][name] = {"of": lab_m.tolist(), "list": bubbles_for(X, lab_m)}
    out["clumps"][name], clab = clumps_for(X)
    out["clumpOf"][name] = clab.tolist()
    out["macros"][name] = macros_for(X, out["clumps"][name], clab)
    # hand-written notes (theme, why the micro clumps are related, message) from data/macro_notes/; attached only
    # while the macro's member clumps still match the ones the note was written for
    nd = ROOT / "data/macro_notes" if IS_WORDS else CACHE / "macro_notes"
    nf, sf = nd / f"notes_{name}.json", nd / f"sig_{name}.json"
    if nf.exists() and sf.exists():
        notes, sigs = json.loads(nf.read_text()), json.loads(sf.read_text())
        by_sig = {tuple(sg): nt for sg, nt in zip(sigs, notes)}
        hit = 0
        for M in out["macros"][name]:
            nt = by_sig.get(tuple(sorted(M[7]["members"])))
            if nt:
                M[7]["note"] = {k: nt[k] for k in ("name", "theme", "why_related", "message")}; hit += 1
        print(f"  {name}: notes attached to {hit}/{len(out['macros'][name])} macro clumps")
    print(f"{name}: {len(out['clumps'][name])} clumps; spread per axis {np.round(X.std(0), 3)}; e.g. " +
          " | ".join(" · ".join(b["label"]) for b in out["clusters"][name]["list"][:3]))
(VIZ / "layouts.json").write_text(json.dumps(out, separators=(",", ":")))
print(f"wrote {VIZ / 'layouts.json'} ({(VIZ / 'layouts.json').stat().st_size / 1e6:.1f} MB)")
