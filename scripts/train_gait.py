"""Train the lightweight GaitSet-lite encoder on silhouettes (train split of CCVID / CASIA-B /
any folder dataset). Small: ~3M params, trains on a 6-8 GB GPU.

  python scripts/train_gait.py --config configs/ccvid.yaml --epochs 60
"""
import argparse
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from reid_rag.config import load_config  # noqa: E402
from reid_rag.datasets import load_dataset, split  # noqa: E402
from reid_rag.gait import build_gait_model, load_silhouettes  # noqa: E402
from scripts.finetune_appearance import batch_hard_triplet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--p", type=int, default=8)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--out", default="checkpoints/gait_setlite.pt")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    recs = split(load_dataset(cfg["dataset"]["name"], cfg["dataset"]["root"]), "train")
    print("loading silhouettes into RAM ...")
    data, by = [], defaultdict(list)
    for r in recs:
        s = load_silhouettes(cfg["dataset"]["sil_root"], r["seq"] or r["id"])
        if len(s) >= 5:
            by[r["pid"]].append(len(data))
            data.append(s)
    pids = sorted(by)
    pmap = {p: i for i, p in enumerate(pids)}
    owner = {i: p for p in pids for i in by[p]}
    model = build_gait_model(256, len(pids)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    iters = max(len(pids) // args.p, 1) * 4
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * iters)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    def sample(i):
        s = data[i]
        idx = np.sort(np.random.choice(len(s), args.frames, replace=len(s) < args.frames))
        return s[idx].astype(np.float32) / 255.0

    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for _ in range(iters):
            chosen = random.sample(pids, min(args.p, len(pids)))
            idx = [j for p in chosen for j in random.choices(by[p], k=args.k)]
            x = torch.from_numpy(np.stack([sample(j) for j in idx])).to(dev)
            if random.random() < 0.5:
                x = x.flip(-1)
            y = torch.tensor([pmap[owner[j]] for j in idx], device=dev)
            emb, logits = model(x)
            loss = batch_hard_triplet(emb, y, 0.2) + 0.1 * F.cross_entropy(logits, y, label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        print(f"epoch {ep + 1}/{args.epochs} loss {tot / iters:.4f}")
        torch.save({"model": model.state_dict(), "dim": 256}, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
