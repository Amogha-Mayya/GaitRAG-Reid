"""End-to-end Retrieval-Augmented re-ID pipeline.

   query ──► [Encode: local CLIP/OSNet + gait] ──► [Retrieve: vector store top-K]
         ──► [Fuse: quality-gated appearance+gait] ──► [Re-rank: k-reciprocal]
         ──► [Gate: is the shortlist ambiguous?] ──yes──► [Augment+Generate: LLM verifies the
              top-C montage with retrieved evidence, returns probabilities + grounded report]
         ──► final ranked gallery + explanation
"""
from __future__ import annotations

import time

import numpy as np

from .fusion import fuse, fused_features
from .llm import LLMVerifier, blend_scores, should_call
from .rerank import k_reciprocal_rerank, rerank_shortlist
from .store import FeatureStore, l2n


def rep_image(rec):
    p = rec["paths"]
    return p[len(p) // 2]


class ReIDRAG:
    def __init__(self, store: FeatureStore, cfg: dict):
        self.store = store
        self.cfg = cfg
        r = cfg["retrieval"]
        self.top_k = r.get("top_k", 10)
        self.fusion = r.get("fusion", "quality_gated") if store.gait is not None else "none"
        self.w = r.get("gait_weight", 0.4)
        self.rerank = r.get("rerank", True)
        self.rr_kw = dict(k1=r.get("rerank_k1", 20), k2=r.get("rerank_k2", 6),
                          lambda_value=r.get("rerank_lambda", 0.3))
        self.rr_mode = r.get("rerank_mode", "shortlist")
        self.rr_top = r.get("rerank_top_n", 100)
        self.llm_cfg = cfg.get("llm", {})
        self.llm = LLMVerifier(self.llm_cfg) if self.llm_cfg.get("enabled") else None
        self.cc = cfg["dataset"].get("eval_mode") == "cc"
        self.g_idx, self.g_meta, self.g_app, self.g_gait, self.g_q = store.subset("gallery")

    # ------------------------------------------------------------------ stage 1-3
    def similarity(self, q_app, q_gait=None, q_qual=None, fusion=None):
        mode = fusion or self.fusion
        return fuse(q_app, self.g_app, q_gait, self.g_gait, q_qual, self.g_q, mode=mode, w=self.w)

    def distances(self, q_app, q_gait=None, q_qual=None, fusion=None, rerank=None):
        mode = fusion or self.fusion
        rerank = self.rerank if rerank is None else rerank
        dist = 1.0 - self.similarity(q_app, q_gait, q_qual, mode)
        if not rerank:
            return dist
        qf = l2n(fused_features(q_app, q_gait, q_qual, mode, self.w))
        gf = l2n(fused_features(self.g_app, self.g_gait, self.g_q, mode, self.w))
        if self.rr_mode == "global":
            return k_reciprocal_rerank(qf, gf, **self.rr_kw)
        return rerank_shortlist(qf, gf, dist, top_n=self.rr_top, **self.rr_kw)

    # ------------------------------------------------------------------ stage 4-5
    def evidence(self, q_rec, order, sims, gait_sims=None):
        cam = q_rec.get("camid")
        lines = [f"Query: camera {cam}." if cam is not None and cam >= 0 else "Query: uploaded crop (camera unknown)."]
        for r, j in enumerate(order, 1):
            g = self.g_meta[j]
            s = f"Candidate {r}: camera {g['camid']}, retrieval rank {r}, fused similarity {sims[j]:.3f}"
            if gait_sims is not None:
                s += f", gait similarity {gait_sims[j]:.3f} (silhouette quality {self.g_q[j]:.2f})"
            lines.append(s + ".")
        return lines

    def llm_refine(self, q_rec, dist_row, sim_row, gait_row=None, force=False):
        """Returns (new_dist_row, llm_output or None)."""
        if self.llm is None:
            return dist_row, None
        C = self.llm_cfg.get("candidates", 5)
        order = np.argsort(dist_row)[:C]
        if not force and not should_call(sim_row[order], self.llm_cfg.get("gate", "margin"),
                                         self.llm_cfg.get("margin", 0.03)):
            return dist_row, None
        out = self.llm.verify(rep_image(q_rec), [rep_image(self.g_meta[j]) for j in order],
                              self.evidence(q_rec, order, sim_row, gait_row), cloth_changing=self.cc)
        if out is None:
            return dist_row, None
        final = blend_scores(sim_row[order], out["probs"], self.llm_cfg.get("blend", 0.3))
        new = dist_row.copy()
        base = dist_row[order].min()
        new[order] = base - 1e-3 - final * 1e-3     # reorder the shortlist, keep it on top
        out["order"] = order.tolist()
        return new, out

    # ------------------------------------------------------------------ full evaluation run
    def run(self, fusion=None, rerank=None, use_llm=False, max_llm_queries=None):
        q_idx, q_meta, q_app, q_gait, q_q = self.store.subset("query")
        t0 = time.time()
        dist = self.distances(q_app, q_gait, q_q, fusion, rerank)
        sims = self.similarity(q_app, q_gait, q_q, fusion)
        llm_used = 0
        if use_llm and self.llm is not None:
            gsim = self.similarity(q_app, q_gait, q_q, "gait_only") if q_gait is not None else None
            n = len(q_meta) if max_llm_queries is None else min(max_llm_queries, len(q_meta))
            for i in range(n):
                dist[i], out = self.llm_refine(q_meta[i], dist[i], sims[i], None if gsim is None else gsim[i])
                llm_used += out is not None
        return dist, q_meta, {"seconds": time.time() - t0, "llm_refined_queries": llm_used,
                              **(self.llm.usage() if self.llm else {})}

    # ------------------------------------------------------------------ single query (website)
    def search(self, q_app, q_rec=None, q_gait=None, q_qual=None, k=None, rerank=None,
               fusion=None, use_llm=False, force_llm=False):
        k = k or self.top_k
        q_app = np.atleast_2d(q_app)
        qg = None if q_gait is None else np.atleast_2d(q_gait)
        qq = None if q_qual is None else np.atleast_1d(q_qual)
        mode = fusion or self.fusion
        if qg is None:
            mode = "none"
        sim = self.similarity(q_app, qg, qq, mode)[0]
        dist = self.distances(q_app, qg, qq, mode, rerank)[0]
        if q_rec is not None:   # drop same-camera same-id matches, as in the evaluation protocol
            for j, g in enumerate(self.g_meta):
                if g["pid"] == q_rec.get("pid") and g["camid"] == q_rec.get("camid"):
                    dist[j] = np.inf
        llm_out = None
        if use_llm and self.llm is not None and q_rec is not None:
            gsim = self.similarity(q_app, qg, qq, "gait_only")[0] if qg is not None else None
            dist, llm_out = self.llm_refine(q_rec, dist, sim, gsim, force=force_llm)
        order = np.argsort(dist)[:k]
        probs = {}
        if llm_out:
            probs = {j: p for j, p in zip(llm_out["order"], llm_out["probs"])}
        results = [{"rank": r + 1, "gallery_index": int(j), "store_index": int(self.g_idx[j]),
                    "id": self.g_meta[j]["id"],
                    "image": rep_image(self.g_meta[j]), "pid": self.g_meta[j]["pid"],
                    "camid": self.g_meta[j]["camid"], "similarity": float(sim[j]),
                    "llm_prob": probs.get(int(j)),
                    "correct": (None if q_rec is None or q_rec.get("pid") is None
                                else bool(self.g_meta[j]["pid"] == q_rec["pid"]))}
                   for r, j in enumerate(order)]
        return {"results": results, "llm": llm_out, "fusion": mode,
                "usage": self.llm.usage() if self.llm else None}
