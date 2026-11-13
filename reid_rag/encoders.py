"""Open-source, local embedding models (run on your GPU, zero API tokens).

AppearanceEncoder
  - 'clip'  : OpenCLIP ViT-B/16 image tower. Zero-shot works but is weak for re-ID;
              fine-tune it with scripts/finetune_appearance.py (ID + triplet loss) and pass
              the checkpoint -> this is the recommended setting for the paper.
  - 'osnet' : OSNet from torchreid (lightweight, strong re-ID-specific baseline).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


def letterbox(img: Image.Image, size=224, fill=(124, 116, 104)):
    """Pad a tall person crop to a square instead of center-cropping away the body."""
    w, h = img.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), fill)
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas.resize((size, size), Image.BICUBIC)


class ReIDHead(nn.Module):
    """CLIP visual tower + BNNeck (+ classifier during training)."""

    def __init__(self, visual, dim, num_classes=0):
        super().__init__()
        self.visual = visual
        self.bnneck = nn.BatchNorm1d(dim)
        self.bnneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(dim, num_classes, bias=False) if num_classes else None

    def forward(self, x):
        f = self.visual(x)
        f = f.float()
        fb = self.bnneck(f)
        if self.training and self.classifier is not None:
            return f, self.classifier(fb)
        return fb


def build_clip_reid(model_name, pretrained, device, num_classes=0):
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    visual = model.visual
    dim = visual.output_dim
    return ReIDHead(visual, dim, num_classes).to(device), preprocess


class AppearanceEncoder:
    def __init__(self, cfg, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.backbone = cfg.get("backbone", "clip")
        self.bs = cfg.get("batch_size", 128)
        if self.backbone == "clip":
            self.model, self.preprocess = build_clip_reid(cfg["clip_model"], cfg["clip_pretrained"], self.device)
            ck = cfg.get("checkpoint")
            if ck:
                sd = torch.load(ck, map_location="cpu")
                sd = {k: v for k, v in sd["model"].items() if not k.startswith("classifier")}
                missing, _ = self.model.load_state_dict(sd, strict=False)
                print(f"[appearance] loaded fine-tuned weights from {ck} (missing={len(missing)})")
            self.model.eval()
            self._tf = lambda im: self.preprocess(letterbox(im))
        elif self.backbone == "osnet":
            try:
                from torchreid.utils import FeatureExtractor
            except ImportError:
                from torchreid.reid.utils import FeatureExtractor  # newer torchreid layout
            self.fx = FeatureExtractor(model_name="osnet_x1_0", model_path=cfg.get("osnet_weights") or "",
                                       device=self.device)
        else:
            raise ValueError(self.backbone)

    @torch.no_grad()
    def encode_images(self, images):
        """images: list of PIL images -> (N, D) float32, L2-normalised."""
        outs = []
        for i in range(0, len(images), self.bs):
            chunk = images[i:i + self.bs]
            if self.backbone == "clip":
                x = torch.stack([self._tf(im.convert("RGB")) for im in chunk]).to(self.device)
                with torch.autocast(self.device if self.device != "cpu" else "cpu",
                                    enabled=self.device == "cuda"):
                    f = self.model(x)
                outs.append(f.float().cpu().numpy())
            else:
                outs.append(self.fx([np.asarray(im.convert("RGB")) for im in chunk]).cpu().numpy())
        f = np.concatenate(outs).astype(np.float32)
        return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)

    def encode_paths(self, paths):
        return self.encode_images([Image.open(p) for p in paths])

    def encode_record(self, rec, frames_per_track=8):
        """Image record -> its embedding. Tracklet -> mean of evenly sampled frame embeddings."""
        paths = rec["paths"]
        if len(paths) > frames_per_track:
            paths = [paths[int(i)] for i in np.linspace(0, len(paths) - 1, frames_per_track)]
        f = self.encode_paths(paths).mean(0)
        return f / max(np.linalg.norm(f), 1e-12)
