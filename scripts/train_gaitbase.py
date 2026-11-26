"""Fine-tune an OpenGait GaitBase checkpoint on the training-split silhouettes (part-wise batch-all
triplet + scaled cross-entropy, SGD with one-cycle schedule). Saves the last model.

  python scripts/train_gaitbase.py --config configs/ccvid_v2.yaml \
      --pretrained /path/to/GaitBase_DA-60000.pt --out checkpoints/gaitbase_ccvid.pt
"""
import argparse
import os
import random
import sys
import tempfile
import time
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from reid_rag.config import load_config  # noqa: E402
from reid_rag.datasets import load_dataset, split  # noqa: E402
from reid_rag.gait import build_gaitbase, load_opengait_weights, load_silhouettes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ccvid_v2.yaml")
    ap.add_argument("--pretrained", required=True, help="official OpenGait GaitBase checkpoint")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--p", type=int, default=8)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cfg = load_config(args.config)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    recs = split(load_dataset(cfg["dataset"]["name"], cfg["dataset"]["root"]), "train")
    sils = {r["seq"]: load_silhouettes(cfg["dataset"]["sil_root"], r["seq"]) for r in recs}
    recs = [r for r in recs if len(sils[r["seq"]]) >= 5]
    pids = sorted({r["pid"] for r in recs})
    pmap = {p: i for i, p in enumerate(pids)}
    by = defaultdict(list)
    for r in recs:
        by[r["pid"]].append(r)
    m = load_opengait_weights(build_gaitbase(len(pids)), args.pretrained).to(dev)
    body = [p for n, p in m.named_parameters() if n != "cls_bin"]
    opt = torch.optim.SGD([{"params": body, "lr": args.lr}, {"params": [m.cls_bin], "lr": args.lr * 10}],
                          momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [args.lr, args.lr * 10], total_steps=args.iters,
                                                pct_start=0.1, anneal_strategy="cos")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    print(f"[gaitbase] {len(recs)} tracklets, {len(pids)} identities, {args.iters} iterations", flush=True)
    m.train()
    t0, total, T = time.time(), 0.0, args.frames
    for it in range(1, args.iters + 1):
        batch, y = [], []
        for pid in random.sample(pids, args.p):
            for r in random.choices(by[pid], k=args.k):
                s = sils[r["seq"]]
                x = s[np.sort(np.random.choice(len(s), T, replace=len(s) < T))]
                if random.random() < 0.5:
                    x = x[:, :, ::-1]
                if random.random() < 0.5:                       # small shift
                    x = np.roll(x, (random.randint(-3, 3), random.randint(-3, 3)), (1, 2))
                batch.append(np.ascontiguousarray(x))
                y.append(pmap[pid])
        x = torch.from_numpy(np.stack(batch).astype(np.float32) / 255.0).to(dev)
        y = torch.tensor(y, device=dev)
        e, logits = m(x)
        parts = e.permute(2, 0, 1)                              # (parts, B, D)
        d = torch.cdist(parts, parts)
        same = y[:, None] == y[None, :]
        eye = torch.eye(len(y), dtype=torch.bool, device=dev)
        tri = F.relu(d.unsqueeze(3) - d.unsqueeze(2) + 0.2)     # (parts, anchor, pos, neg)
        mask = (same & ~eye).unsqueeze(2) & (~same).unsqueeze(1)
        tri = tri[:, mask]
        triplet = (tri.sum(1) / (tri > 0).sum(1).clamp(min=1)).mean()
        ce = F.cross_entropy(16 * logits, y[:, None].expand(-1, 16), label_smoothing=0.1)
        loss = triplet + ce
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        total += loss.item()
        if it % 200 == 0:
            print(f"iter {it}/{args.iters}  loss {total / 200:.4f}  {time.time() - t0:.0f}s", flush=True)
            total = 0.0
    ck = {"arch": "gaitbase", "model": {k: v for k, v in m.state_dict().items() if k != "cls_bin"},
          "args": vars(args)}
    try:
        torch.save(ck, args.out)
        saved = args.out
    except (OSError, RuntimeError) as err:                # e.g. disk full: do not lose the run
        saved = os.path.join(tempfile.gettempdir(), os.path.basename(args.out))
        print(f"[gaitbase] could not write {args.out} ({err}); saving to {saved}", flush=True)
        torch.save(ck, saved)
    print(f"[gaitbase] saved {saved}")


if __name__ == "__main__":
    main()
