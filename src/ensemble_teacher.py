"""Vote of several fine-tuned MiniLM runs, and teacher labels for unrated phrases.

python src/ensemble_teacher.py vote  M1 M2 ...   : average the models' saved validation/test predictions, pick cut points
                                                   on validation, score test once -> results_ensemble.json
python src/ensemble_teacher.py label M1 M2 ...   : the averaged models score every UNRATED phrase of the TRAIN sentences
                                                   (1.28M; no validation/test text is touched) -> data/models/teacher_labels.npz
"""
import json, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
cmd, names = sys.argv[1], sys.argv[2:]


def gold(name):
    return np.array(pq.read_table(ROOT / f"data/sst_full/{name}.parquet").to_pydict()["label"], np.float32)


if cmd == "vote":
    sys.argv = [sys.argv[0]]
    from finetune_minilm_utils import tune, scores
    va_y, te_y = gold("validation"), gold("test")
    pv = np.mean([np.load(ROOT / f"data/models/{n}/val_preds.npy") for n in names], 0)
    pt = np.mean([np.load(ROOT / f"data/models/{n}/test_preds.npy") for n in names], 0)
    th, cuts = tune(pv, va_y); r = scores(pt, te_y, th, cuts)
    each = {n: scores(np.load(ROOT / f"data/models/{n}/test_preds.npy"), te_y, *tune(np.load(ROOT / f"data/models/{n}/val_preds.npy"), va_y)) for n in names}
    out = {"models": names, "vote_test": r, "each_test": each}
    (ROOT / f"results_ensemble_{len(names)}.json").write_text(json.dumps(out, indent=1))
    for n, e in each.items():
        print(f"{n:22} SST-2 {e['sst2']:.1%}  SST-5 {e['sst5']:.1%}")
    print(f"{'VOTE':22} SST-2 {r['sst2']:.1%}  SST-5 {r['sst5']:.1%}")
else:
    import torch
    from transformers import AutoModel, AutoTokenizer
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    info = json.load(open(ROOT / "data/spans/info.json")); T = (ROOT / "data/spans/spans.txt").read_text().split("\n")
    idx = [i for i, h in enumerate(info["human"]) if h is None and info["sentences"][info["sentence"][i]]["split"] == "train"]
    texts = [T[i] for i in idx]; order = np.argsort([len(t) for t in texts]); P = np.zeros(len(texts), np.float32)

    class Net(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.enc = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2"); s.head = torch.nn.Linear(384, 1)

        def forward(s, b):
            h = s.enc(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1).float()
            return torch.sigmoid(s.head((h * m).sum(1) / m.sum(1)).squeeze(-1))
    tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    for n in names:
        net = Net().to(dev); net.load_state_dict(torch.load(ROOT / f"data/models/{n}/net.pt", map_location=dev)); net.eval()
        with torch.no_grad():
            for k in range(0, len(texts), 512):
                ii = order[k:k + 512]
                b = {x: v.to(dev) for x, v in tok([texts[i] for i in ii], padding=True, truncation=True, max_length=96, return_tensors="pt").items()}
                P[ii] += net(b).float().cpu().numpy() / len(names)
                if k % 102400 == 0:
                    print(f"{n}: {k:,}/{len(texts):,}", flush=True)
    np.savez(ROOT / "data/models/teacher_labels.npz", texts=np.array(texts), labels=P)
    print(f"labelled {len(texts):,} phrases; mean {P.mean():.3f}")
