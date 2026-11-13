"""k-reciprocal re-ranking (Zhong et al., CVPR 2017). Training-free and token-free.

Operates on L2-normalised features; returns a re-ranked (Q, G) distance matrix.
Memory is O((Q+G)^2): fine for Market-1501 / CCVID; for MSMT17 run it on the top-K
shortlist only (see `rerank_shortlist`).
"""
from __future__ import annotations

import numpy as np


def _pairwise_sq(a, b):
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
    return np.maximum(d, 0)


def k_reciprocal_rerank(qf, gf, k1=20, k2=6, lambda_value=0.3):
    q_num = qf.shape[0]
    feats = np.concatenate([qf, gf]).astype(np.float32)
    all_num = feats.shape[0]
    original_dist = _pairwise_sq(feats, feats)
    original_dist = original_dist / np.maximum(original_dist.max(axis=0, keepdims=True), 1e-12)
    original_dist = original_dist.T
    V = np.zeros((all_num, all_num), dtype=np.float32)
    initial_rank = np.argsort(original_dist, axis=1).astype(np.int32)

    for i in range(all_num):
        fwd = initial_rank[i, :k1 + 1]
        bwd = initial_rank[fwd, :k1 + 1]
        k_recip = fwd[np.where(bwd == i)[0]]
        k_recip_exp = k_recip
        for cand in k_recip:
            c_fwd = initial_rank[cand, :int(np.around(k1 / 2)) + 1]
            c_bwd = initial_rank[c_fwd, :int(np.around(k1 / 2)) + 1]
            c_recip = c_fwd[np.where(c_bwd == cand)[0]]
            if len(np.intersect1d(c_recip, k_recip)) > 2 / 3 * len(c_recip):
                k_recip_exp = np.append(k_recip_exp, c_recip)
        k_recip_exp = np.unique(k_recip_exp)
        weight = np.exp(-original_dist[i, k_recip_exp])
        V[i, k_recip_exp] = weight / weight.sum()

    original_dist = original_dist[:q_num]
    if k2 != 1:
        V_qe = np.zeros_like(V)
        for i in range(all_num):
            V_qe[i] = V[initial_rank[i, :k2]].mean(axis=0)
        V = V_qe
    inv_index = [np.where(V[:, i] != 0)[0] for i in range(all_num)]
    jaccard = np.zeros((q_num, all_num), dtype=np.float32)
    for i in range(q_num):
        temp_min = np.zeros((1, all_num), dtype=np.float32)
        non_zero = np.where(V[i] != 0)[0]
        for j in non_zero:
            idx = inv_index[j]
            temp_min[0, idx] += np.minimum(V[i, j], V[idx, j])
        jaccard[i] = 1 - temp_min / (2 - temp_min)
    final = jaccard * (1 - lambda_value) + original_dist * lambda_value
    return final[:, q_num:]


def rerank_shortlist(qf, gf, dist, top_n=100, **kw):
    """Re-rank only each query's top_n gallery items (scales to large galleries)."""
    out = dist.copy()
    for i in range(qf.shape[0]):
        idx = np.argsort(dist[i])[:top_n]
        rr = k_reciprocal_rerank(qf[i:i + 1], gf[idx], **kw)[0]
        out[i, idx] = rr - rr.max() + dist[i, idx].min() - 1e-3  # keep shortlist ahead of the rest
    return out
