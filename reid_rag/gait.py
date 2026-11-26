"""Gait branch: silhouette extraction, OpenGait-style normalisation, quality score,
and a lightweight set-based gait encoder (GaitSet-lite) trainable on a small GPU.

Silhouettes are stored as  <sil_root>/<seq>/<frame>.png  (64x44, uint8 0/255).
"""
from __future__ import annotations

import glob
import os

import numpy as np
from PIL import Image

SIL_H, SIL_W = 64, 44


# ------------------------------------------------------------------ normalisation
def normalize_silhouette(mask: np.ndarray, h=SIL_H, w=SIL_W):
    """Crop to the person, scale to height h, centre horizontally on the mass centroid,
    output (h, w) uint8. Returns None if the mask is empty / degenerate."""
    mask = (mask > 127).astype(np.uint8) * 255 if mask.max() > 1 else mask.astype(np.uint8) * 255
    rows = np.where(mask.sum(1) > 0)[0]
    if len(rows) < 8:
        return None
    mask = mask[rows[0]:rows[-1] + 1]
    ratio = mask.shape[1] / mask.shape[0]
    nw = max(int(h * ratio), 1)
    img = np.asarray(Image.fromarray(mask).resize((nw, h), Image.BILINEAR))
    cols = img.sum(0)
    if cols.sum() == 0:
        return None
    cx = int((np.cumsum(cols) > cols.sum() / 2).argmax())
    half = w // 2
    pad = np.zeros((h, nw + 2 * half), np.uint8)
    pad[:, half:half + nw] = img
    out = pad[:, cx:cx + w]
    return out if out.shape == (h, w) else None


def silhouette_quality(sils: np.ndarray, target_frames=30):
    """Score in [0,1]: length coverage x fraction of frames with plausible area/shape.
    Used by quality-gated fusion to down-weight gait when silhouettes are poor."""
    if sils is None or len(sils) == 0:
        return 0.0
    area = (sils > 127).reshape(len(sils), -1).mean(1)
    med = np.median(area) + 1e-6
    ok = (area > 0.5 * med) & (area < 1.5 * med) & (area > 0.05)
    # temporal smoothness: large jumps in area indicate segmentation flicker / occlusion
    jumps = np.abs(np.diff(area)) / med if len(area) > 1 else np.zeros(1)
    smooth = float(np.clip(1 - jumps.mean(), 0, 1))
    coverage = min(1.0, len(sils) / target_frames)
    return float(coverage * ok.mean() * (0.5 + 0.5 * smooth))


def load_silhouettes(sil_root, seq):
    files = sorted(glob.glob(os.path.join(sil_root, seq, "*.png")))
    if not files:
        return np.zeros((0, SIL_H, SIL_W), np.uint8)
    return np.stack([np.asarray(Image.open(f).convert("L")) for f in files])


def gait_energy_image(sils):
    return sils.astype(np.float32).mean(0) / 255.0 if len(sils) else np.zeros((SIL_H, SIL_W), np.float32)


# ------------------------------------------------------------------ segmentation (extraction)
class PersonSegmenter:
    """torchvision DeepLabV3-MobileNetV3 person masks (class 15 in VOC labels)."""

    def __init__(self, device=None):
        import torch
        import torchvision
        from torchvision.models.segmentation import (DeepLabV3_MobileNet_V3_Large_Weights,
                                                     deeplabv3_mobilenet_v3_large)
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        w = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
        self.model = deeplabv3_mobilenet_v3_large(weights=w).eval().to(self.device)
        self.tf = w.transforms()
        _ = torchvision

    def __call__(self, images, bs=32):
        torch = self.torch
        masks = []
        with torch.no_grad():
            for i in range(0, len(images), bs):
                chunk = images[i:i + bs]
                sizes = [im.size for im in chunk]
                # frames in a tracklet can differ in size: resize to one fixed person-shaped size so they batch
                x = torch.stack([self.tf(im.convert("RGB").resize((192, 384), Image.BILINEAR))
                                 for im in chunk]).to(self.device)
                out = self.model(x)["out"].argmax(1).cpu().numpy()
                for m, (w, h) in zip(out, sizes):
                    m = (m == 15).astype(np.uint8) * 255
                    masks.append(np.asarray(Image.fromarray(m).resize((w, h), Image.NEAREST)))
        return masks


# ------------------------------------------------------------------ model
def build_gait_model(dim=256, num_classes=0):
    import torch
    import torch.nn as nn

    class SetLite(nn.Module):
        """Frame CNN -> set max-pooling over time -> horizontal pyramid pooling -> FC."""

        def __init__(self):
            super().__init__()

            def blk(i, o, pool):
                layers = [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.1, True),
                          nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.1, True)]
                if pool:
                    layers.append(nn.MaxPool2d(2))
                return nn.Sequential(*layers)

            self.cnn = nn.Sequential(blk(1, 32, True), blk(32, 64, True), blk(64, 128, False))
            self.bins = (1, 2, 4, 8)
            self.fc = nn.Linear(128 * sum(self.bins) * 2, dim)
            self.bn = nn.BatchNorm1d(dim)
            self.cls = nn.Linear(dim, num_classes, bias=False) if num_classes else None

        def forward(self, x):                    # x: (B, T, H, W) in [0,1]
            b, t, h, w = x.shape
            f = self.cnn(x.reshape(b * t, 1, h, w))
            f = f.reshape(b, t, *f.shape[1:]).max(1)[0]          # set pooling (order-free)
            parts = []
            for n in self.bins:
                z = f.reshape(b, f.shape[1], n, -1)
                parts += [z.mean(-1), z.amax(-1)]
            z = torch.cat([p.flatten(1) for p in parts], 1)
            emb = self.fc(z)
            emb_bn = self.bn(emb)
            if self.training and self.cls is not None:
                return emb, self.cls(emb_bn)
            return emb_bn

    return SetLite()


def build_gaitbase(num_classes=0):
    """GaitBase (OpenGait, Fan et al., CVPR 2023): ResNet-9 frame encoder -> set max-pooling over
    time -> 16 horizontal parts -> per-part FC. Evaluation output is the concatenation of the
    L2-normalised part embeddings, so cosine similarity equals the mean per-part cosine."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models.resnet import BasicBlock

    class Conv(nn.Module):
        def __init__(self, i, o):
            super().__init__()
            self.conv = nn.Conv2d(i, o, 3, 1, 1, bias=False)

        def forward(self, x):
            return self.conv(x)

    class GaitBase(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1, self.bn1 = Conv(1, 64), nn.BatchNorm2d(64)
            prev = 64
            for i, (o, st) in enumerate(zip([64, 128, 256, 512], [1, 2, 2, 1]), 1):
                down = None if (st == 1 and prev == o) else nn.Sequential(
                    nn.Conv2d(prev, o, 1, st, bias=False), nn.BatchNorm2d(o))
                setattr(self, f"layer{i}", nn.Sequential(BasicBlock(prev, o, st, down)))
                prev = o
            self.fc_bin = nn.Parameter(nn.init.xavier_uniform_(torch.zeros(16, 512, 256)))
            self.bnn = nn.BatchNorm1d(4096)
            self.cls_bin = (nn.Parameter(nn.init.xavier_uniform_(torch.zeros(16, 256, num_classes)))
                            if num_classes else None)

        def forward(self, x):                    # x: (B, T, H, W) in [0,1]
            b, t, h, w = x.shape
            f = F.relu(self.bn1(self.conv1(x.reshape(b * t, 1, h, w))))
            f = self.layer4(self.layer3(self.layer2(self.layer1(f))))
            f = f.reshape(b, t, *f.shape[1:]).max(1)[0]
            z = f.reshape(b, f.shape[1], 16, -1)
            z = z.mean(-1) + z.amax(-1)                                   # (B, 512, 16)
            e = torch.einsum("bcp,pcd->bdp", z, self.fc_bin)              # (B, 256, 16)
            if self.training and self.cls_bin is not None:
                n = self.bnn(e.reshape(b, -1)).reshape(b, 256, 16)
                logits = torch.einsum("bdp,pdk->bkp", F.normalize(n, dim=1), F.normalize(self.cls_bin, dim=1))
                return e, logits
            return F.normalize(e, dim=1).flatten(1) / 4.0

    return GaitBase()


def load_opengait_weights(model, path):
    """Load an official OpenGait GaitBase (Baseline) checkpoint into build_gaitbase()."""
    import torch
    sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
    new = {}
    for k, v in sd.items():
        kl = k.lower()
        if kl.startswith("backbone.forward_block."):
            new[k.split("forward_block.", 1)[1]] = v
        elif kl == "fcs.fc_bin":
            new["fc_bin"] = v
        elif kl.startswith("bnnecks.bn1d."):
            new["bnn." + k.rsplit(".", 1)[1]] = v
    missing, unexpected = model.load_state_dict(new, strict=False)
    if [m for m in missing if m != "cls_bin"] or unexpected:
        raise ValueError(f"{path} is not a matching GaitBase checkpoint: missing={missing} unexpected={unexpected}")
    return model


class GaitEncoder:
    """Loads a GaitSet-lite checkpoint (scripts/train_gait.py) or a GaitBase one
    (scripts/train_gaitbase.py, marked arch='gaitbase'). frames=0 uses every frame."""

    def __init__(self, checkpoint, frames=30, device=None):
        import torch
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        sd = torch.load(checkpoint, map_location="cpu")
        if sd.get("arch") == "gaitbase":
            self.dim = 4096
            self.model = build_gaitbase().to(self.device)
            self.model.load_state_dict(sd["model"])
        else:
            self.dim = sd.get("dim", 256)
            self.model = build_gait_model(self.dim).to(self.device)
            self.model.load_state_dict({k: v for k, v in sd["model"].items() if not k.startswith("cls")},
                                       strict=False)
        self.model.eval()
        self.frames = frames

    def encode(self, sils):
        torch = self.torch
        if len(sils) == 0:
            return None
        n = min(self.frames, len(sils)) if self.frames else len(sils)
        idx = np.linspace(0, len(sils) - 1, n).astype(int)
        x = torch.from_numpy(sils[idx].astype(np.float32) / 255.0)[None].to(self.device)
        with torch.no_grad():
            f = self.model(x)[0].cpu().numpy()
        return f / max(np.linalg.norm(f), 1e-12)
