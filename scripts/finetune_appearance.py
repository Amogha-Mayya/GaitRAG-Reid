"""Fine-tune the OpenCLIP image tower for re-ID (ID loss + batch-hard triplet, BNNeck).
Zero-shot CLIP is a weak re-ID retriever; ~30 epochs on Market-1501 fit on one 8-12 GB GPU
with batch 64 + AMP. This is the 'retriever training' stage of the RAG pipeline.

  python scripts/finetune_appearance.py --config configs/market1501.yaml --epochs 30
"""
import argparse
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset, Sampler  # noqa: E402
from torchvision import transforms as T  # noqa: E402

from reid_rag.config import load_config  # noqa: E402
from reid_rag.datasets import load_dataset, split  # noqa: E402
from reid_rag.encoders import build_clip_reid, letterbox  # noqa: E402

MEAN, STD = (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)


class TrainSet(Dataset):
    def __init__(self, recs):
        pids = sorted({r["pid"] for r in recs})
        self.map = {p: i for i, p in enumerate(pids)}
        self.recs = recs
        self.tf = T.Compose([T.RandomHorizontalFlip(), T.Pad(10), T.RandomCrop(224),
                             T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), T.Normalize(MEAN, STD),
                             T.RandomErasing(p=0.5, value="random")])

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        im = letterbox(Image.open(random.choice(r["paths"])).convert("RGB"))
        return self.tf(im), self.map[r["pid"]]


class PKSampler(Sampler):
    def __init__(self, recs, p=16, k=4):
        self.by = defaultdict(list)
        for i, r in enumerate(recs):
            self.by[r["pid"]].append(i)
        self.p, self.k = p, k

    def __iter__(self):
        pids = list(self.by)
        random.shuffle(pids)
        for s in range(0, len(pids) - self.p + 1, self.p):
            for pid in pids[s:s + self.p]:
                pool = self.by[pid]
                yield from (random.sample(pool, self.k) if len(pool) >= self.k else random.choices(pool, k=self.k))

    def __len__(self):
        return (len(self.by) // self.p) * self.p * self.k


def batch_hard_triplet(f, y, margin=0.3):
    f = F.normalize(f, dim=1)
    d = torch.cdist(f, f)
    same = y[:, None] == y[None, :]
    hp = (d * same).max(1)[0]
    hn = (d + same * 1e4).min(1)[0]
    return F.relu(hp - hn + margin).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--p", type=int, default=16)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--out", default="checkpoints/clip_reid.pt")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    recs = split(load_dataset(cfg["dataset"]["name"], cfg["dataset"]["root"]), "train")
    ds = TrainSet(recs)
    dl = DataLoader(ds, batch_size=args.p * args.k, sampler=PKSampler(recs, args.p, args.k),
                    num_workers=4, drop_last=True, pin_memory=True)
    model, _ = build_clip_reid(cfg["appearance"]["clip_model"], cfg["appearance"]["clip_pretrained"],
                               dev, num_classes=len(ds.map))
    opt = torch.optim.AdamW([{"params": model.visual.parameters(), "lr": args.lr},
                             {"params": list(model.bnneck.parameters()) + list(model.classifier.parameters()),
                              "lr": args.lr * 100}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * len(dl))
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev)
            with torch.autocast("cuda", enabled=dev == "cuda"):
                f, logits = model(x)
                loss = F.cross_entropy(logits.float(), y, label_smoothing=0.1) + batch_hard_triplet(f.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        print(f"epoch {ep + 1}/{args.epochs}  loss {tot / max(len(dl), 1):.4f}")
        torch.save({"model": model.state_dict(), "num_classes": len(ds.map)}, args.out)
    print(f"saved {args.out}; set appearance.checkpoint={args.out} and rebuild the index")


if __name__ == "__main__":
    main()
