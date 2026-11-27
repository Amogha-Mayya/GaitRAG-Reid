"""Run the ablation grid on a built store and write results/<dataset>.json for the website.

  python scripts/evaluate.py --config configs/market1501.yaml
  python scripts/evaluate.py --config configs/ccvid.yaml --llm --llm-queries 300

Rows produced (when applicable):
  A  appearance retrieval only                       (dense RAG retriever baseline)
  B  A + k-reciprocal re-ranking
  G  gait only
  F  fixed appearance+gait fusion
  Q  quality-gated fusion (ours)
  QR Q + re-ranking
  FN, QN  same-scale (z-scored) fixed and quality-gated fusion, only with --norm
  *+LLM  uncertainty-gated LLM verification on top of the best row (subset of queries)
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np  # noqa: E402

from reid_rag.config import load_config  # noqa: E402
from reid_rag.metrics import evaluate  # noqa: E402
from reid_rag.pipeline import ReIDRAG  # noqa: E402
from reid_rag.store import FeatureStore  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--llm", action="store_true", help="also evaluate the LLM stage (uses API tokens)")
    ap.add_argument("--llm-queries", type=int, default=200, help="evaluate LLM on the first N queries only")
    ap.add_argument("--out", default=None)
    ap.add_argument("--norm", action="store_true", help="add the same-scale fusion rows FN and QN")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    if args.llm:
        cfg["llm"]["enabled"] = True
    store = FeatureStore.load(cfg["store"]["dir"])
    rag = ReIDRAG(store, cfg)
    mode = cfg["dataset"].get("eval_mode", "standard")
    has_gait = store.gait is not None

    grid = [("A", "Appearance retrieval (dense top-K)", "none", False),
            ("B", "A + k-reciprocal re-ranking", "none", True)]
    if has_gait:
        grid += [("G", "Gait only", "gait_only", False),
                 ("F", "Fixed fusion (w=%.2f)" % rag.w, "fixed", False),
                 ("Q", "Quality-gated fusion (ours)", "quality_gated", False),
                 ("QR", "Quality-gated fusion + re-ranking (ours)", "quality_gated", True)]
    if has_gait and args.norm:
        grid += [("FN", "Same-scale fixed fusion (w=%.2f)" % rag.w, "fixed_norm", False),
                 ("QN", "Same-scale quality-gated fusion", "quality_gated_norm", False)]
    rows = []
    for key, name, fusion, rr in grid:
        dist, q_meta, stats = rag.run(fusion=fusion, rerank=rr)
        m = evaluate(dist, q_meta, rag.g_meta, mode)
        m.pop("per_query_ap")
        rows.append({"key": key, "name": name, "fusion": fusion, "rerank": rr, **m, **stats})
        print(f"{key:>3} {name:<45} mAP {m['mAP']:6.2f}  R1 {m['rank1']:6.2f}  R5 {m['rank5']:6.2f}")

    if args.llm:
        best = max(rows, key=lambda r: r["mAP"])
        n = args.llm_queries
        # fair comparison: same query subset with and without the LLM stage
        dist0, q_meta, _ = rag.run(fusion=best["fusion"], rerank=best["rerank"])
        dist1, _, stats = rag.run(fusion=best["fusion"], rerank=best["rerank"], use_llm=True, max_llm_queries=n)
        sub = slice(0, min(n, len(q_meta)))
        m0 = evaluate(dist0[sub], q_meta[sub], rag.g_meta, mode)
        m1 = evaluate(dist1[sub], q_meta[sub], rag.g_meta, mode)
        for mm in (m0, m1):
            mm.pop("per_query_ap")
        rows.append({"key": best["key"] + "-sub", "name": f"{best['name']} [first {n} queries]",
                     "fusion": best["fusion"], "rerank": best["rerank"], **m0})
        rows.append({"key": best["key"] + "+LLM", "name": f"{best['name']} + gated LLM verifier [first {n} queries]",
                     "fusion": best["fusion"], "rerank": best["rerank"], **m1, **stats,
                     "llm_model": cfg["llm"]["model"], "llm_gate": cfg["llm"]["gate"],
                     "llm_margin": cfg["llm"]["margin"]})
        print(f"LLM subset: mAP {m0['mAP']:.2f} -> {m1['mAP']:.2f}, R1 {m0['rank1']:.2f} -> {m1['rank1']:.2f}; "
              f"calls={stats.get('llm_calls')} tokens={stats.get('prompt_tokens')}+{stats.get('completion_tokens')}")

    out = args.out or os.path.join("results", f"{store.info.get('dataset', 'run')}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"dataset": store.info.get("dataset"), "eval_mode": mode, "store_info": store.info,
               "num_gallery": int(len(rag.g_meta)), "rows": rows}, open(out, "w"), indent=1,
              default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    print(f"[eval] wrote {out}")


if __name__ == "__main__":
    main()
