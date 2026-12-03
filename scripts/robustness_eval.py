"""Robustness test on CCVID: damage the *query* frames, re-extract silhouettes, re-encode, and
compare appearance only with appearance + gait. Settings: docs/ROBUSTNESS_PROTOCOL.local.md.

  python scripts/robustness_eval.py gallery                      # clean gallery gait features
  python scripts/robustness_eval.py query    --condition dim     # damaged query features
  python scripts/robustness_eval.py evaluate --condition dim     # -> results/robustness/dim.json
  python scripts/robustness_eval.py report                       # -> docs/ROBUSTNESS.local.md
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from reid_rag.config import load_config  # noqa: E402
from reid_rag.datasets import load_dataset  # noqa: E402
from reid_rag.fusion import fuse  # noqa: E402
from reid_rag.metrics import evaluate  # noqa: E402
from reid_rag.store import FeatureStore, l2n  # noqa: E402

CONDITIONS = ("clean", "lowres", "dim", "blur", "gray")
SEEDS = (0, 1, 2, 3)
GAIT = ("checkpoints/gaitbase_ccvid.pt", "checkpoints/gaitbase_ccvid_s1.pt", "checkpoints/gaitbase_ccvid_s2.pt")
CONFIG = "configs/ccvid_v2.yaml"
BLUR, DIM, SHRINK, MAX_SIL = 15, 0.25, 4, 60
MODES = (("A", "none"), ("G", "gait_only"), ("F", "fixed"), ("Q", "quality_gated"),
         ("FN", "fixed_norm"), ("QN", "quality_gated_norm"))


def damage(im, condition):
    im = im.convert("RGB")
    if condition == "clean":
        return im
    if condition == "lowres":
        w, h = im.size
        small = im.resize((max(1, w // SHRINK), max(1, h // SHRINK)), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)
    if condition == "gray":
        return im.convert("L").convert("RGB")
    a = np.asarray(im).astype(np.float32)
    if condition == "dim":
        a = a * DIM
    elif condition == "blur":
        p = np.pad(a, ((0, 0), (BLUR // 2, BLUR // 2), (0, 0)), mode="edge")
        c = np.cumsum(np.pad(p, ((0, 0), (1, 0), (0, 0))), axis=1, dtype=np.float64)
        a = (c[:, BLUR:] - c[:, :-BLUR]) / BLUR
    else:
        raise ValueError(condition)
    return Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8))


class QueryFrames:
    def __init__(self, recs, condition, n_app):
        self.recs, self.condition, self.n_app = recs, condition, n_app

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        paths = self.recs[i]["paths"]
        app = paths
        if len(app) > self.n_app:           # same frame choice as AppearanceEncoder.encode_record
            app = [app[int(k)] for k in np.linspace(0, len(app) - 1, self.n_app)]
        load = lambda ps: [damage(Image.open(p), self.condition) for p in ps]
        return load(app), load(paths[:MAX_SIL])


def records(cfg, split):
    return [r for r in load_dataset(cfg["dataset"]["name"], cfg["dataset"]["root"]) if r["split"] == split]


def gait_features(encoders, sils):
    out = []
    for g in encoders:
        f = g.encode(sils)
        out.append(np.zeros(g.dim, np.float32) if f is None else f)
    return out


def run_gallery(cfg, args):
    from reid_rag.gait import GaitEncoder, load_silhouettes, silhouette_quality
    recs = records(cfg, "gallery")
    frames = cfg["gait"].get("frames")
    encs = [GaitEncoder(c, frames) for c in GAIT]
    gait, qual = [], []
    for r in recs:
        sils = load_silhouettes(cfg["dataset"]["sil_root"], r["seq"] or r["id"])
        gait.append(gait_features(encs, sils))
        qual.append(silhouette_quality(sils, frames or 30) if len(sils) else 0.0)
    np.savez(os.path.join(args.store_dir, "gallery.npz"), gait=np.array(gait).transpose(1, 0, 2),
             quality=np.array(qual, np.float32), ids=np.array([r["id"] for r in recs]))
    print(f"[gallery] {len(recs)} tracklets saved")


def run_query(cfg, args):
    from torch.utils.data import DataLoader
    from reid_rag.encoders import AppearanceEncoder
    from reid_rag.gait import GaitEncoder, PersonSegmenter, normalize_silhouette, silhouette_quality
    recs = records(cfg, "query")[: args.limit]
    frames = cfg["gait"].get("frames")
    apps = [AppearanceEncoder(dict(cfg["appearance"], checkpoint=f"checkpoints/clip_reid_ccvid_v2_s{s}.pt"))
            for s in SEEDS]
    assert all(a.flip for a in apps)
    encs = [GaitEncoder(c, frames) for c in GAIT]
    seg = PersonSegmenter()
    data = QueryFrames(recs, args.condition, cfg["appearance"].get("frames_per_track", 8))
    loader = DataLoader(data, batch_size=None, num_workers=args.workers, collate_fn=lambda x: x,
                        prefetch_factor=2 if args.workers else None)
    app, gait, qual, nsil = [], [], [], []
    t0 = time.time()
    for i, (app_frames, sil_frames) in enumerate(loader):
        row = []
        for enc in apps:
            f = enc._features(app_frames).mean(0)
            row.append(f / max(np.linalg.norm(f), 1e-12))
        app.append(row)
        sils = [s for s in (normalize_silhouette(m) for m in seg(sil_frames)) if s is not None]
        sils = np.stack(sils) if sils else np.zeros((0, 64, 44), np.uint8)
        gait.append(gait_features(encs, sils))
        qual.append(silhouette_quality(sils, frames or 30) if len(sils) else 0.0)
        nsil.append(len(sils))
        if (i + 1) % 50 == 0 or i + 1 == len(recs):
            print(f"[{args.condition}] {i + 1}/{len(recs)}  {time.time() - t0:.0f}s", flush=True)
    out = os.path.join(args.store_dir, f"query_{args.condition}.npz")
    np.savez(out + ".tmp.npz", app=np.array(app).transpose(1, 0, 2), gait=np.array(gait).transpose(1, 0, 2),
             quality=np.array(qual, np.float32), nsil=np.array(nsil), ids=np.array([r["id"] for r in recs]))
    os.replace(out + ".tmp.npz", out)
    print(f"[{args.condition}] saved {out}")


def run_evaluate(cfg, args):
    q = np.load(os.path.join(args.store_dir, f"query_{args.condition}.npz"))
    g = np.load(os.path.join(args.store_dir, "gallery.npz"))
    w = cfg["retrieval"]["gait_weight"]
    rows, control = [], []
    for s in SEEDS:
        st = FeatureStore.load(f"stores/ccvid_v2_s{s}")
        _, qm, sq_app, sq_gait, _ = st.subset("query")
        _, gm, g_app, sg_gait, _ = st.subset("gallery")
        assert [r["id"] for r in qm] == list(q["ids"]) and [r["id"] for r in gm] == list(g["ids"])
        q_app = l2n(q["app"][s])
        if args.condition == "clean":      # must match the features built by scripts/build_index.py
            control.append({"appearance_seed": s,
                            "min_cos_appearance": float((q_app * sq_app).sum(1).min()),
                            "min_cos_gait_query": float((l2n(q["gait"][0]) * sq_gait).sum(1).min()),
                            "min_cos_gait_gallery": float((l2n(g["gait"][0]) * sg_gait).sum(1).min())})
        for k, ck in enumerate(GAIT):
            qg, gg = l2n(q["gait"][k]), l2n(g["gait"][k])
            for key, mode in MODES:
                sim = fuse(q_app, g_app, qg, gg, q["quality"], g["quality"], mode=mode, w=w)
                m = evaluate(1.0 - sim, qm, gm, "cc")
                m.pop("per_query_ap"), m.pop("cmc")
                rows.append({"appearance_seed": s, "gait_model": ck, "key": key, "fusion": mode, **m})
    out = args.out or f"results/robustness/{args.condition}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"condition": args.condition, "gait_weight": w, "num_gallery": len(g["ids"]),
               "queries_without_silhouette": int((q["nsil"] == 0).sum()),
               "mean_silhouettes_per_query": float(q["nsil"].mean()),
               "clean_control": control, "rows": rows}, open(out, "w"), indent=1)
    print(f"[evaluate] wrote {out}")
    for c in control:
        print("  control", c)


def run_report(cfg, args):
    res = {c: json.load(open(p)) for c in CONDITIONS
           for p in [f"results/robustness/{c}.json"] if os.path.exists(p)}

    def vals(c, key, metric, gaits=(GAIT[0],)):
        return np.array([np.mean([r[metric] for r in res[c]["rows"]
                                  if r["key"] == key and r["appearance_seed"] == s and r["gait_model"] in gaits])
                         for s in SEEDS])

    fmt = lambda v: f"{v.mean():.2f} ± {v.std(ddof=1):.2f}"
    names = {"A": "Appearance only", "G": "Gait only", "F": "Fixed (original)", "Q": "Quality-gated (original)",
             "FN": "Same-scale fixed (primary)", "QN": "Same-scale quality-gated"}
    out = ["# Robustness results (written from results/robustness/*.json)", "",
           f"Last update: {time.strftime('%d %b %H:%M')}. Query damaged, gallery clean, CCVID cloth-changing.",
           "Mean ± sample standard deviation over 4 appearance seeds. Gait model: seed 0 unless stated.", "",
           "## Pass rule (primary fusion)", "",
           "| Condition | A Rank-1 | FN Rank-1 | Gain per seed | Mean gain | Verdict |", "|---|---|---|---|---|---|"]
    for c in res:
        d = vals(c, "FN", "rank1") - vals(c, "A", "rank1")
        verdict = ("control, not judged" if c == "clean"
                   else "PASS" if (d > 0).all() and d.mean() >= 1.0 else "fail")
        out.append(f"| {c} | {fmt(vals(c, 'A', 'rank1'))} | {fmt(vals(c, 'FN', 'rank1'))} | "
                   f"{', '.join(f'{x:+.2f}' for x in d)} | {d.mean():+.2f} | {verdict} |")
    for metric, label in (("rank1", "Rank-1"), ("mAP", "mAP")):
        out += ["", f"## {label}, all methods", "", "| Method | " + " | ".join(res) + " |",
                "|---|" + "---|" * len(res)]
        for key, name in names.items():
            out.append(f"| {name} | " + " | ".join(fmt(vals(c, key, metric)) for c in res) + " |")
    out += ["", "## Gain over appearance only, averaged over the 3 gait seeds (secondary)", "",
            "| Condition | FN Rank-1 gain | FN mAP gain | Queries without silhouette | Mean silhouettes per query |",
            "|---|---|---|---|---|"]
    for c in res:
        d1 = vals(c, "FN", "rank1", GAIT) - vals(c, "A", "rank1", GAIT)
        d2 = vals(c, "FN", "mAP", GAIT) - vals(c, "A", "mAP", GAIT)
        out.append(f"| {c} | {d1.mean():+.2f} | {d2.mean():+.2f} | {res[c]['queries_without_silhouette']} | "
                   f"{res[c]['mean_silhouettes_per_query']:.1f} |")
    open("docs/ROBUSTNESS.local.md", "w").write("\n".join(out) + "\n")
    print("[report] wrote docs/ROBUSTNESS.local.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=("gallery", "query", "evaluate", "report"))
    ap.add_argument("--condition", choices=CONDITIONS, default="clean")
    ap.add_argument("--store-dir", default="stores/robust")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="first N queries only (timing runs)")
    args = ap.parse_args()
    cfg = load_config(CONFIG)
    os.makedirs(args.store_dir, exist_ok=True)
    {"gallery": run_gallery, "query": run_query, "evaluate": run_evaluate, "report": run_report}[args.task](cfg, args)


if __name__ == "__main__":
    main()
