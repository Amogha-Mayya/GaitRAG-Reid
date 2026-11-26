"""Stronger appearance training for the retriever: CLIP ViT-B/16 at 256x128, ID + batch-hard
triplet loss (BNNeck), several frames per tracklet averaged during training, identity sampling that
spreads each identity over its outfits, warm-up + cosine schedule. Trains on the train split only for
a fixed number of iterations and saves the last model (nothing is selected on query/gallery).

  python scripts/finetune_appearance_v2.py --config configs/ccvid_v2.yaml --seed 0 \
      --out checkpoints/clip_reid_ccvid_v2_s0.pt
  python scripts/finetune_appearance_v2.py --config configs/market1501_v2.yaml --iters 6000 --p 16 \
      --out checkpoints/clip_reid_market_v2.pt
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
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset, Sampler  # noqa: E402
from torchvision import transforms as T  # noqa: E402

from reid_rag.config import load_config  # noqa: E402
from reid_rag.datasets import load_dataset, split  # noqa: E402
from reid_rag.encoders import CLIP_MEAN, CLIP_STD, build_clip_reid  # noqa: E402
from scripts.finetune_appearance import batch_hard_triplet  # noqa: E402


class ClipSet(Dataset):
    """One item = `frames` frames of a tracklet (1 for image datasets), augmented consistently."""

    def __init__(self, recs, size, frames):
        self.recs, self.size, self.t = recs, tuple(size), frames
        self.map = {p: i for i, p in enumerate(sorted({r["pid"] for r in recs}))}

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        paths = r["paths"]
        H, W = self.size
        edges = np.linspace(0, len(paths), self.t + 1)          # one random frame per temporal segment
        idx = [min(int(random.uniform(edges[k], edges[k + 1])), len(paths) - 1) for k in range(self.t)]
        flip = random.random() < 0.5
        dx, dy = random.randint(0, 20), random.randint(0, 20)
        jit = [random.uniform(0.8, 1.2) for _ in range(3)]
        erase = None
        if random.random() < 0.5:
            area = random.uniform(0.02, 0.25) * H * W
            ratio = random.uniform(0.3, 3.3)
            eh = min(H - 1, int(round((area * ratio) ** .5)))
            ew = min(W - 1, int(round((area / ratio) ** .5)))
            erase = (random.randint(0, H - eh), random.randint(0, W - ew), eh, ew)
        out = []
        for j in idx:
            im = Image.open(paths[j]).convert("RGB").resize((W, H), Image.BICUBIC)
            if flip:
                im = im.transpose(Image.FLIP_LEFT_RIGHT)
            im = T.functional.crop(T.functional.pad(im, 10), dy, dx, H, W)
            im = T.functional.adjust_brightness(im, jit[0])
            im = T.functional.adjust_contrast(im, jit[1])
            im = T.functional.adjust_saturation(im, jit[2])
            x = T.functional.normalize(T.functional.to_tensor(im), CLIP_MEAN, CLIP_STD)
            if erase:
                y0, x0, eh, ew = erase
                x[:, y0:y0 + eh, x0:x0 + ew] = torch.randn(3, eh, ew)
            out.append(x)
        return torch.stack(out), self.map[r["pid"]]


class OutfitPKSampler(Sampler):
    """`iters` batches of P identities x K items, each identity's K spread across its outfits."""

    def __init__(self, recs, p, k, iters, use_outfits=True):
        self.by = defaultdict(lambda: defaultdict(list))
        for i, r in enumerate(recs):                      # without outfit labels every item is its own group
            self.by[r["pid"]][r["clothes"] if use_outfits else i].append(i)
        self.p, self.k, self.iters = p, k, iters

    def __iter__(self):
        pool = []
        for _ in range(self.iters):
            if len(pool) < self.p:
                new = list(self.by)
                random.shuffle(new)
                pool += [x for x in new if x not in pool]
            chosen, pool = pool[:self.p], pool[self.p:]
            for pid in chosen:
                outfits = list(self.by[pid])
                random.shuffle(outfits)
                for j in range(self.k):
                    yield random.choice(self.by[pid][outfits[j % len(outfits)]])

    def __len__(self):
        return self.iters * self.p * self.k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ccvid_v2.yaml")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--p", type=int, default=8)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--frames", type=int, default=4, help="frames per tracklet (video datasets)")
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-outfit-labels", action="store_true",
                    help="ignore the training clothes labels when sampling batches")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    cfg = load_config(args.config)
    app = cfg["appearance"]
    if not app.get("input_size"):
        raise SystemExit("set appearance.input_size (e.g. [256, 128]) in the config")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    recs = split(load_dataset(cfg["dataset"]["name"], cfg["dataset"]["root"]), "train")
    frames = args.frames if any(len(r["paths"]) > 1 for r in recs) else 1
    ds = ClipSet(recs, app["input_size"], frames)
    dl = DataLoader(ds, batch_size=args.p * args.k, 
                    sampler=OutfitPKSampler(recs, args.p, args.k, args.iters, not args.no_outfit_labels),
                    num_workers=args.workers, drop_last=True, pin_memory=True)
    model, _ = build_clip_reid(app["clip_model"], app["clip_pretrained"], dev, num_classes=len(ds.map),
                               input_size=app["input_size"])
    nn.init.normal_(model.classifier.weight, std=0.001)
    head = [x for x in list(model.bnneck.parameters()) + list(model.classifier.parameters()) if x.requires_grad]
    opt = torch.optim.AdamW([{"params": model.visual.parameters(), "lr": args.lr},
                             {"params": head, "lr": args.lr * 100}], weight_decay=1e-4)
    warm = max(args.iters // 10, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: (i + 1) / warm if i < warm
        else 0.5 * (1 + np.cos(np.pi * (i - warm) / max(args.iters - warm, 1))))
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    print(f"[train] {len(recs)} items, {len(ds.map)} identities, {frames} frame(s) per item, "
          f"{args.iters} iterations, seed {args.seed}", flush=True)
    model.train()
    t0, total = time.time(), 0.0
    for it, (x, y) in enumerate(dl, 1):
        x, y = x.to(dev, non_blocking=True), y.to(dev)
        b, t = x.shape[:2]
        with torch.autocast("cuda", enabled=dev == "cuda"):
            f = model.visual(x.flatten(0, 1)).reshape(b, t, -1).mean(1)      # temporal average
        f = f.float()
        logits = model.classifier(model.bnneck(f))
        loss = F.cross_entropy(logits, y, label_smoothing=0.1) + batch_hard_triplet(f, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        total += loss.item()
        if it % 100 == 0:
            print(f"iter {it}/{args.iters}  loss {total / 100:.4f}  {time.time() - t0:.0f}s", flush=True)
            total = 0.0
    ck = {"model": {k: v for k, v in model.state_dict().items() if not k.startswith("classifier")},
          "num_classes": len(ds.map), "args": vars(args)}
    try:
        torch.save(ck, args.out)
        saved = args.out
    except (OSError, RuntimeError) as e:                  # e.g. disk full: do not lose the run
        saved = os.path.join(tempfile.gettempdir(), os.path.basename(args.out))
        print(f"[train] could not write {args.out} ({e}); saving to {saved}", flush=True)
        torch.save(ck, saved)
    print(f"[train] saved {saved}")


if __name__ == "__main__":
    main()
