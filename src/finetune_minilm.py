"""Fine-tune MiniLM (all-MiniLM-L6-v2, 22.7M params) on the Stanford Sentiment Treebank, locally (Apple MPS).

Model: MiniLM -> mean pooling (as in the frozen setup) -> linear -> sigmoid = sentiment 0..1. Loss: squared error
against the human score, so one model gives both SST-2 (pos/neg) and SST-5 (five levels).
Train data (the usual setup): the 8,544 train sentences + every rated phrase of those sentences. Nothing from
validation or test sentences. The decision cut points are picked on validation, then test is scored once.
Output: data/models/minilm-sst/ (weights) + results_finetune.json
Usage: python src/finetune_minilm.py [--model NAME] [--epochs 3] [--lr 1e-4] [--bs 64] [--out DIR]
"""
import argparse, json, math, random, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--bs", type=int, default=64); ap.add_argument("--out", default="minilm-sst")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--extra", default="", help="npz with texts + soft labels (teacher-labelled phrases) added to training")
a = ap.parse_args()
ROOT = Path(__file__).resolve().parent.parent
torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
dev = "mps" if torch.backends.mps.is_available() else "cpu"


def sents(name):
    t = pq.read_table(ROOT / f"data/sst_full/{name}.parquet").to_pydict()
    return [s.replace("|", " ") for s in t["tokens"]], np.array(t["label"], np.float32)


tr_s, tr_y = sents("train"); va_s, va_y = sents("validation"); te_s, te_y = sents("test")
info = json.load(open(ROOT / "data/spans/info.json")); T = (ROOT / "data/spans/spans.txt").read_text().split("\n")
pairs = dict(zip(tr_s, tr_y.tolist()))
for i, h in enumerate(info["human"]):
    if h is not None and info["sentences"][info["sentence"][i]]["split"] == "train":
        pairs.setdefault(T[i], (h + 1) / 2)
if a.extra:                                             # teacher labels for unrated phrases (gold ones win)
    E = np.load(a.extra)
    for t, y in zip(E["texts"].tolist(), E["labels"].tolist()):
        pairs.setdefault(t, y)
X, Y = list(pairs), np.array(list(pairs.values()), np.float32)
print(f"train items {len(X):,} (sentences {len(tr_s):,} + phrases)  device {dev}", flush=True)

tok = AutoTokenizer.from_pretrained(a.model)


class Net(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.enc = AutoModel.from_pretrained(a.model); s.head = torch.nn.Linear(s.enc.config.hidden_size, 1)

    def forward(s, b):
        h = s.enc(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1).float()
        return torch.sigmoid(s.head((h * m).sum(1) / m.sum(1)).squeeze(-1))


net = Net().to(dev)
enc = lambda xs: {k: v.to(dev) for k, v in tok(xs, padding=True, truncation=True, max_length=96, return_tensors="pt").items()}


@torch.no_grad()
def predict(xs, bs=256):
    net.eval(); out = []
    order = np.argsort([len(x) for x in xs])                      # similar lengths together = less padding
    for k in range(0, len(xs), bs):
        out.append(net(enc([xs[i] for i in order[k:k + bs]])).float().cpu().numpy())
    p = np.empty(len(xs), np.float32); p[order] = np.concatenate(out); net.train(); return p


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


steps = a.epochs * math.ceil(len(X) / a.bs); warm = int(0.06 * steps)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * max(0.0, (steps - s) / (steps - warm)))
OUT = ROOT / f"data/models/{a.out}"; best, step, t0, hist = -1, 0, time.time(), []
for ep in range(a.epochs):
    idx = np.random.permutation(len(X)); run = 0
    for k in range(0, len(X), a.bs):
        bi = idx[k:k + a.bs]
        loss = torch.nn.functional.mse_loss(net(enc([X[i] for i in bi])), torch.tensor(Y[bi], device=dev))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        step += 1; run = 0.98 * run + 0.02 * loss.item() if run else loss.item()
        if step % 200 == 0:
            el = time.time() - t0
            print(f"ep {ep + 1} step {step}/{steps} loss {run:.4f}  {el / 60:.1f} min, ~{el / step * (steps - step) / 60:.0f} min left", flush=True)
    v = scores(predict(va_s), va_y); hist.append({"epoch": ep + 1, **v})
    print(f"== epoch {ep + 1} validation  SST-2 {v['sst2']:.1%}  SST-5 {v['sst5']:.1%}", flush=True)
    if v["sst2"] + v["sst5"] > best:
        best = v["sst2"] + v["sst5"]; OUT.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), OUT / "net.pt"); tok.save_pretrained(OUT)

net.load_state_dict(torch.load(OUT / "net.pt", map_location=dev))
pv, pt = predict(va_s), predict(te_s); th, cuts = tune(pv, va_y)
res = {"model": a.model, "epochs": a.epochs, "lr": a.lr, "train_items": len(X), "history": hist,
       "test_default_cuts": scores(pt, te_y), "test_tuned_cuts": scores(pt, te_y, th, cuts), "threshold": th, "cuts": cuts,
       "minutes": round((time.time() - t0) / 60, 1)}
(ROOT / f"results_finetune_{a.out}.json").write_text(json.dumps(res, indent=1))
np.save(OUT / "test_preds.npy", pt); np.save(OUT / "val_preds.npy", pv)
print(f"\nTEST  SST-2 {res['test_tuned_cuts']['sst2']:.1%}  SST-5 {res['test_tuned_cuts']['sst5']:.1%}   (default cuts: "
      f"{res['test_default_cuts']['sst2']:.1%} / {res['test_default_cuts']['sst5']:.1%})  {res['minutes']} min", flush=True)
