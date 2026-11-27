"""Appearance + gait fusion at the similarity level.

  none           : appearance only
  fixed          : s = (1-w) * s_app + w * s_gait
  quality_gated  : w_ij = w_max * sqrt(q_i * q_j) where q is the silhouette quality of the
                   query / gallery tracklet. Bad silhouettes (occlusion, short tracks)
                   automatically push the decision back to appearance.
  gait_only      : s_gait (for ablations)
  fixed_norm, quality_gated_norm
                 : same rules as above, but each score is first z-scored per query over the
                   gallery, so that both cues are on the same scale (no labels used).
"""
from __future__ import annotations

import numpy as np


def cosine(a, b):
    return a @ b.T


def zscore(s, eps=1e-8):
    """Per-query (row-wise) z-score. A constant row (e.g. no silhouette) becomes all zeros."""
    std = s.std(axis=1, keepdims=True)
    return np.where(std > eps, (s - s.mean(axis=1, keepdims=True)) / np.maximum(std, eps), 0.0)


def fuse(q_app, g_app, q_gait=None, g_gait=None, q_qual=None, g_qual=None,
         mode="quality_gated", w=0.4):
    s_app = cosine(q_app, g_app)
    if mode == "none" or q_gait is None or g_gait is None:
        return s_app
    s_gait = cosine(q_gait, g_gait)
    if mode == "gait_only":
        return s_gait
    if mode.endswith("_norm"):
        s_app, s_gait, mode = zscore(s_app), zscore(s_gait), mode[: -len("_norm")]
    if mode == "fixed":
        return (1 - w) * s_app + w * s_gait
    if mode == "quality_gated":
        qq = np.ones(len(q_gait)) if q_qual is None else q_qual
        gq = np.ones(len(g_gait)) if g_qual is None else g_qual
        W = w * np.sqrt(np.outer(qq, gq))
        return (1 - W) * s_app + W * s_gait
    raise ValueError(f"unknown fusion mode {mode}")


def fused_features(app, gait=None, qual=None, mode="quality_gated", w=0.4):
    """Concatenated feature whose dot product approximates the fused similarity
    (exact for 'fixed'); used so k-reciprocal re-ranking can run on fused features."""
    if mode == "none" or gait is None:
        return app
    if mode.endswith("_norm"):
        raise ValueError(f"{mode} works on scores only; re-ranking on joined features is not defined for it")
    if mode == "gait_only":
        return gait
    if mode == "quality_gated" and qual is not None:
        wi = w * np.asarray(qual)[:, None]
        return np.concatenate([np.sqrt(1 - wi) * app, np.sqrt(wi) * gait], 1)
    return np.concatenate([np.sqrt(1 - w) * app, np.sqrt(w) * gait], 1)
