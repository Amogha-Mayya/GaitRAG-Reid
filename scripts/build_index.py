"""Offline indexing: encode query + gallery with LOCAL open-source models and write the
vector store (features.npz + meta.json). Costs zero API tokens.

  python scripts/build_index.py --config configs/market1501.yaml
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np  # noqa: E402
from tqdm import tqdm  # noqa: E402

from reid_rag.config import load_config  # noqa: E402
from reid_rag.datasets import load_dataset  # noqa: E402
from reid_rag.store import FeatureStore  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. appearance.backbone=osnet")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    ds = cfg["dataset"]
    recs = [r for r in load_dataset(ds["name"], ds["root"]) if r["split"] in ("query", "gallery")]
    print(f"[index] {ds['name']}: {sum(r['split']=='query' for r in recs)} queries, "
          f"{sum(r['split']=='gallery' for r in recs)} gallery items")

    from reid_rag.encoders import AppearanceEncoder
    enc = AppearanceEncoder(cfg["appearance"])
    t0 = time.time()
    is_video = any(len(r["paths"]) > 1 for r in recs)
    if not is_video:
        paths = [r["paths"][0] for r in recs]
        bs = cfg["appearance"].get("batch_size", 128)
        app = np.concatenate([enc.encode_paths(paths[i:i + bs])
                              for i in tqdm(range(0, len(paths), bs), desc="appearance")])
    else:
        fpt = cfg["appearance"].get("frames_per_track", 8)
        app = np.stack([enc.encode_record(r, fpt) for r in tqdm(recs, desc="appearance")])
    t_app = time.time() - t0

    gait = quality = None
    if cfg["gait"].get("enabled"):
        from reid_rag.gait import GaitEncoder, load_silhouettes, silhouette_quality
        if not ds.get("sil_root"):
            raise SystemExit("gait.enabled=true needs dataset.sil_root (run scripts/extract_silhouettes.py)")
        genc = GaitEncoder(cfg["gait"]["checkpoint"], cfg["gait"].get("frames", 30))
        gait, quality = [], []
        for r in tqdm(recs, desc="gait"):
            sils = load_silhouettes(ds["sil_root"], r["seq"] or r["id"])
            f = genc.encode(sils)
            gait.append(np.zeros(genc.model.fc.out_features, np.float32) if f is None else f)
            quality.append(0.0 if f is None else silhouette_quality(sils, cfg["gait"].get("frames", 30)))
        gait, quality = np.stack(gait), np.array(quality, np.float32)

    info = {"dataset": ds["name"], "root": os.path.abspath(ds["root"]),
            "backbone": cfg["appearance"]["backbone"], "checkpoint": cfg["appearance"].get("checkpoint"),
            "dim": int(app.shape[1]), "encode_seconds": round(t_app, 1),
            "imgs_per_sec": round(sum(len(r["paths"]) if is_video else 1 for r in recs) / max(t_app, 1e-6), 1),
            "eval_mode": ds.get("eval_mode", "standard"), "has_gait": gait is not None,
            "api_tokens_used_for_embeddings": 0}
    FeatureStore(recs, app, gait, quality, info).save(cfg["store"]["dir"])
    print(f"[index] saved store to {cfg['store']['dir']}  ({info})")


if __name__ == "__main__":
    main()
