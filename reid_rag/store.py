"""The 'knowledge base' of the RAG pipeline: a vector store of gallery embeddings plus
metadata (identity, camera, clothes, paths, gait quality).

Uses FAISS inner-product search (cosine on L2-normalised vectors) when available,
otherwise exact numpy search. Everything is saved as plain .npz + .json.
"""
from __future__ import annotations

import json
import os

import numpy as np

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None


def l2n(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


class VectorIndex:
    def __init__(self, feats):
        self.feats = l2n(feats)
        self.index = None
        if faiss is not None and len(self.feats):
            self.index = faiss.IndexFlatIP(self.feats.shape[1])
            self.index.add(self.feats)

    def search(self, q, k):
        q = l2n(np.atleast_2d(q))
        k = min(k, len(self.feats))
        if self.index is not None:
            sims, idx = self.index.search(q, k)
            return sims, idx
        sims = q @ self.feats.T
        idx = np.argsort(-sims, axis=1)[:, :k]
        return np.take_along_axis(sims, idx, 1), idx

    def all_sims(self, q):
        return l2n(np.atleast_2d(q)) @ self.feats.T


class FeatureStore:
    """Holds query+gallery features for one dataset. Arrays are aligned with `meta`."""

    def __init__(self, meta, app, gait=None, gait_quality=None, info=None):
        self.meta = meta
        self.app = l2n(app)
        self.gait = l2n(gait) if gait is not None else None
        self.gait_quality = (np.asarray(gait_quality, np.float32) if gait_quality is not None
                             else (np.ones(len(meta), np.float32) if gait is not None else None))
        self.info = info or {}

    # ---------- persistence
    def save(self, d):
        os.makedirs(d, exist_ok=True)
        arrays = {"app": self.app}
        if self.gait is not None:
            arrays.update(gait=self.gait, gait_quality=self.gait_quality)
        np.savez_compressed(os.path.join(d, "features.npz"), **arrays)
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump({"info": self.info, "records": self.meta}, f)

    @classmethod
    def load(cls, d):
        z = np.load(os.path.join(d, "features.npz"))
        m = json.load(open(os.path.join(d, "meta.json")))
        return cls(m["records"], z["app"], z["gait"] if "gait" in z else None,
                   z["gait_quality"] if "gait_quality" in z else None, m.get("info"))

    # ---------- views
    def indices(self, split):
        return np.array([i for i, r in enumerate(self.meta) if r["split"] == split], dtype=np.int64)

    def subset(self, split):
        idx = self.indices(split)
        return (idx, [self.meta[i] for i in idx], self.app[idx],
                None if self.gait is None else self.gait[idx],
                None if self.gait is None else self.gait_quality[idx])
