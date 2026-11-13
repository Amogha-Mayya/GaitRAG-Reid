"""Standard re-ID evaluation: CMC and mAP (Market-1501 protocol).

For each query, gallery items with the same identity AND the same camera are removed
(standard mode). In cloth-changing mode ('cc') gallery items with the same identity AND
the same clothes are also removed, so only clothes-changed matches count.
"""
from __future__ import annotations

import numpy as np


def valid_mask(q, g_pids, g_cams, g_clothes, mode="standard"):
    same_pid = g_pids == q["pid"]
    remove = same_pid & (g_cams == q["camid"])
    if mode == "cc":
        remove |= same_pid & (g_clothes == q["clothes"])
    return ~remove


def evaluate(dist, q_meta, g_meta, mode="standard", max_rank=50):
    """dist: (Q, G) distance matrix (smaller = more similar)."""
    g_pids = np.array([g["pid"] for g in g_meta])
    g_cams = np.array([g["camid"] for g in g_meta])
    g_clothes = np.array([g["clothes"] for g in g_meta])
    cmc_all, aps, n_valid = [], [], 0
    for i, q in enumerate(q_meta):
        order = np.argsort(dist[i], kind="stable")
        keep = valid_mask(q, g_pids, g_cams, g_clothes, mode)[order]
        matches = (g_pids[order] == q["pid"])[keep].astype(np.float32)
        if matches.sum() == 0:          # identity absent from gallery -> skip (official protocol)
            continue
        n_valid += 1
        cmc = matches.cumsum()
        cmc[cmc > 1] = 1
        cmc_all.append(cmc[:max_rank] if len(cmc) >= max_rank
                       else np.pad(cmc, (0, max_rank - len(cmc)), constant_values=1))
        hits = matches.cumsum()
        precision = hits / (np.arange(len(matches)) + 1)
        aps.append(float((precision * matches).sum() / matches.sum()))
    if n_valid == 0:
        raise RuntimeError("No query has a valid match in the gallery.")
    cmc = np.mean(np.stack(cmc_all), axis=0)
    return {"mAP": float(np.mean(aps)) * 100,
            "rank1": float(cmc[0]) * 100, "rank5": float(cmc[4]) * 100,
            "rank10": float(cmc[9]) * 100, "rank20": float(cmc[min(19, max_rank - 1)]) * 100,
            "cmc": [round(float(c) * 100, 3) for c in cmc], "num_queries": n_valid,
            "per_query_ap": aps}
