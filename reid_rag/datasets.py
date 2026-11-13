"""Dataset parsers. Every parser returns a list of `Record` dicts:

    {"id": str, "paths": [img, ...], "pid": int, "camid": int,
     "clothes": str, "split": "train"|"query"|"gallery", "seq": str|None}

Image datasets have one path per record; video datasets (tracklets) have many.
`seq` is the relative tracklet id used to locate silhouettes for the gait branch.
"""
from __future__ import annotations

import glob
import os
import re

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def _rec(rid, paths, pid, camid, split, clothes=None, seq=None):
    return {"id": rid, "paths": paths, "pid": int(pid), "camid": int(camid),
            "clothes": clothes if clothes is not None else str(pid), "split": split, "seq": seq}


# ---------------------------------------------------------------- Market-1501
_MARKET = re.compile(r"([-\d]+)_c(\d+)")


def load_market1501(root):
    """Market-1501 (also used for the toy dataset, which shares its naming scheme)."""
    out = []
    for split, sub in (("train", "bounding_box_train"), ("query", "query"), ("gallery", "bounding_box_test")):
        for p in sorted(glob.glob(os.path.join(root, sub, "*.jpg"))):
            m = _MARKET.search(os.path.basename(p))
            if not m:
                continue
            pid, cam = int(m.group(1)), int(m.group(2))
            if pid == -1:          # junk boxes are ignored by the official protocol
                continue
            out.append(_rec(f"{split}/{os.path.basename(p)}", [p], pid, cam, split))
    if not out:
        raise FileNotFoundError(f"No Market-1501 images under {root}")
    return out


# ---------------------------------------------------------------- MSMT17 (V1 list files)
def load_msmt17(root):
    out = []
    lists = {"train": ("list_train.txt", "train"), "val": ("list_val.txt", "train"),
             "query": ("list_query.txt", "test"), "gallery": ("list_gallery.txt", "test")}
    for split, (lst, sub) in lists.items():
        f = os.path.join(root, lst)
        if not os.path.exists(f):
            continue
        for line in open(f):
            rel, pid = line.split()
            cam = int(os.path.basename(rel).split("_")[2])
            s = "train" if split == "val" else split
            out.append(_rec(f"{s}/{rel}", [os.path.join(root, sub, rel)], pid, cam, s))
    if not out:
        raise FileNotFoundError(f"No MSMT17 list files under {root}")
    return out


# ---------------------------------------------------------------- CCVID (video, cloth-changing)
def load_ccvid(root):
    """CCVID: lines '<session>/<tracklet> <pid> <clothes_label>' in train/query/gallery.txt.
    Camera parsing follows the official Simple-CCReID loader."""
    out = []
    for split in ("train", "query", "gallery"):
        f = os.path.join(root, f"{split}.txt")
        if not os.path.exists(f):
            continue
        for line in open(f):
            parts = line.split()
            if len(parts) < 3:
                continue
            rel, pid, clothes = parts[:3]
            session = rel.split("/")[0]
            try:
                cam = int(rel.split("_")[1])
            except (IndexError, ValueError):
                cam = 0
            if session == "session3":
                cam += 12
            frames = sorted(p for p in glob.glob(os.path.join(root, rel, "*")) if p.lower().endswith(IMG_EXT))
            if not frames:
                continue
            out.append(_rec(f"{split}/{rel}", frames, pid, cam, split, clothes=clothes, seq=rel))
    if not out:
        raise FileNotFoundError(f"No CCVID tracklets under {root}")
    return out


# ---------------------------------------------------------------- Generic folder
def load_folder(root):
    """root/{train,query,gallery}/<pid>/<files or tracklet dirs>.
    Camera id is parsed from '_c<k>' in the file name if present; otherwise query=0, gallery=1
    so that no gallery item is filtered out."""
    out = []
    for split in ("train", "query", "gallery"):
        for pid_dir in sorted(glob.glob(os.path.join(root, split, "*"))):
            if not os.path.isdir(pid_dir):
                continue
            pid = int(re.sub(r"\D", "", os.path.basename(pid_dir)) or 0)
            for item in sorted(os.listdir(pid_dir)):
                p = os.path.join(pid_dir, item)
                m = _MARKET.search(item)
                cam = int(m.group(2)) if m else (0 if split == "query" else 1)
                if os.path.isdir(p):
                    frames = sorted(x for x in glob.glob(os.path.join(p, "*")) if x.lower().endswith(IMG_EXT))
                    if frames:
                        rel = os.path.relpath(p, os.path.join(root, split))
                        out.append(_rec(f"{split}/{rel}", frames, pid, cam, split, seq=rel))
                elif item.lower().endswith(IMG_EXT):
                    out.append(_rec(f"{split}/{os.path.basename(pid_dir)}/{item}", [p], pid, cam, split))
    return out


LOADERS = {"market1501": load_market1501, "toy": load_market1501,
           "msmt17": load_msmt17, "ccvid": load_ccvid, "folder": load_folder}


def load_dataset(name, root):
    if name not in LOADERS:
        raise ValueError(f"Unknown dataset '{name}'. Options: {list(LOADERS)}")
    return LOADERS[name](root)


def split(records, s):
    return [r for r in records if r["split"] == s]
