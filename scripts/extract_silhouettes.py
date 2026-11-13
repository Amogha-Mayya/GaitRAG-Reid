"""Extract normalised 64x44 gait silhouettes from RGB tracklets (e.g. CCVID) with an
open-source segmenter (DeepLabV3-MobileNetV3, runs locally).

  python scripts/extract_silhouettes.py --config configs/ccvid.yaml --out data/CCVID_sil
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

from reid_rag.config import load_config  # noqa: E402
from reid_rag.datasets import load_dataset  # noqa: E402
from reid_rag.gait import PersonSegmenter, normalize_silhouette  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-frames", type=int, default=60, help="cap frames per tracklet to save time")
    ap.add_argument("--reverse", action="store_true", help="process tracklets from the end (second worker)")
    ap.add_argument("--device", default=None, help="e.g. cuda:4")
    args = ap.parse_args()
    cfg = load_config(args.config)
    recs = load_dataset(cfg["dataset"]["name"], cfg["dataset"]["root"])
    seg = PersonSegmenter(args.device)
    done = set()
    for r in tqdm(recs[::-1] if args.reverse else recs):
        seq = r["seq"] or r["id"]
        if seq in done:
            continue
        done.add(seq)
        d = os.path.join(args.out, seq)
        if os.path.isdir(d) and os.listdir(d):
            continue
        os.makedirs(d, exist_ok=True)
        paths = r["paths"][:args.max_frames]
        masks = seg([Image.open(p) for p in paths])
        for p, m in zip(paths, masks):
            s = normalize_silhouette(m)
            if s is not None:
                Image.fromarray(s).save(os.path.join(d, os.path.splitext(os.path.basename(p))[0] + ".png"))


if __name__ == "__main__":
    main()
