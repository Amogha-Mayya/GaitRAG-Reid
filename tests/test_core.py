"""CPU-only tests (no torch needed): metrics, re-ranking, fusion, store, gated LLM (mocked),
evaluation script and website routes, on synthetic features.

  python tests/test_core.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from reid_rag import llm as llm_mod  # noqa: E402
from reid_rag.config import load_config  # noqa: E402
from reid_rag.datasets import load_dataset  # noqa: E402
from reid_rag.fusion import fuse, fused_features  # noqa: E402
from reid_rag.metrics import evaluate  # noqa: E402
from reid_rag.pipeline import ReIDRAG  # noqa: E402
from reid_rag.rerank import k_reciprocal_rerank  # noqa: E402
from reid_rag.store import FeatureStore, VectorIndex  # noqa: E402


def test_metrics_exact():
    q = [{"pid": 1, "camid": 1, "clothes": "a"}]
    g = [{"pid": 1, "camid": 1, "clothes": "a"},   # same cam -> ignored
         {"pid": 2, "camid": 2, "clothes": "b"},
         {"pid": 1, "camid": 2, "clothes": "a"},
         {"pid": 1, "camid": 3, "clothes": "c"}]
    d = np.array([[0.0, 0.1, 0.2, 0.3]])
    m = evaluate(d, q, g)
    assert m["rank1"] == 0.0 and m["rank5"] == 100.0
    assert abs(m["mAP"] - 100 * (0.5 + 2 / 3) / 2) < 1e-6
    m_cc = evaluate(d, q, g, mode="cc")                  # same-clothes match removed
    assert abs(m_cc["mAP"] - 50.0) < 1e-6


def synth_store(tmp, n_id=40, gait=True):
    rng = np.random.default_rng(0)
    proto_a, proto_g = rng.normal(size=(n_id, 64)), rng.normal(size=(n_id, 32))
    meta, A, G, Q = [], [], [], []
    img = os.path.join(tmp, "x.jpg")
    from PIL import Image
    Image.new("RGB", (64, 128), (120, 40, 40)).save(img)
    for pid in range(n_id):
        for k in range(5):
            split = "query" if k == 0 else "gallery"
            clothes = f"{pid}_{k % 2}"
            # clothes change corrupts appearance; gait stays stable
            a = proto_a[pid] + rng.normal(scale=0.6 + 1.2 * (k % 2), size=64)
            meta.append({"id": f"{split}/{pid}_{k}", "paths": [img], "pid": pid, "camid": k,
                         "clothes": clothes, "split": split, "seq": None})
            A.append(a)
            G.append(proto_g[pid] + rng.normal(scale=0.8, size=32))
            Q.append(rng.uniform(0.6, 1.0))
    return FeatureStore(meta, np.array(A), np.array(G) if gait else None, np.array(Q) if gait else None,
                        {"dataset": "synthetic", "backbone": "synthetic", "dim": 64, "imgs_per_sec": 0})


def test_rerank_and_index():
    rng = np.random.default_rng(1)
    qf, gf = rng.normal(size=(5, 16)), rng.normal(size=(30, 16))
    qf /= np.linalg.norm(qf, axis=1, keepdims=True)
    gf /= np.linalg.norm(gf, axis=1, keepdims=True)
    d = k_reciprocal_rerank(qf, gf, k1=6, k2=3)
    assert d.shape == (5, 30) and np.isfinite(d).all()
    sims, idx = VectorIndex(gf).search(qf, 4)
    assert idx.shape == (5, 4) and np.all(np.diff(sims, axis=1) <= 1e-6)


def test_pipeline_fusion_helps(tmp):
    store = synth_store(tmp)
    store.save(os.path.join(tmp, "store"))
    store = FeatureStore.load(os.path.join(tmp, "store"))
    cfg = load_config(None, ["dataset.eval_mode=cc", f"store.dir={tmp}/store"])
    rag = ReIDRAG(store, cfg)
    res = {}
    for mode in ("none", "quality_gated"):
        dist, qm, _ = rag.run(fusion=mode, rerank=False)
        res[mode] = evaluate(dist, qm, rag.g_meta, "cc")["mAP"]
    dist, qm, _ = rag.run(fusion="quality_gated", rerank=True)
    res["qr"] = evaluate(dist, qm, rag.g_meta, "cc")["mAP"]
    print("  synthetic cc mAP:", {k: round(v, 1) for k, v in res.items()})
    assert res["quality_gated"] > res["none"]
    return store, cfg


def test_norm_fusion():
    rng = np.random.default_rng(2)
    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    qa, ga = unit(rng.normal(size=(4, 16))), unit(rng.normal(size=(20, 16)))
    qg, gg = unit(rng.normal(size=(4, 8))), unit(rng.normal(size=(20, 8)))
    qq, gq = rng.uniform(size=4), rng.uniform(size=20)
    sa, sg = qa @ ga.T, qg @ gg.T
    z = lambda s: (s - s.mean(1, keepdims=True)) / s.std(1, keepdims=True)
    assert np.allclose(fuse(qa, ga, qg, gg, mode="fixed_norm", w=0.4), 0.6 * z(sa) + 0.4 * z(sg))
    W = 0.4 * np.sqrt(np.outer(qq, gq))
    assert np.allclose(fuse(qa, ga, qg, gg, qq, gq, mode="quality_gated_norm", w=0.4),
                       (1 - W) * z(sa) + W * z(sg))
    assert np.allclose(fuse(qa, ga, qg, gg, mode="fixed", w=0.4), 0.6 * sa + 0.4 * sg)   # unchanged
    s = fuse(qa, ga, np.zeros_like(qg), gg, mode="fixed_norm", w=0.4)      # no silhouettes
    assert np.isfinite(s).all() and np.allclose(s, 0.6 * z(sa))
    try:
        fused_features(qa, qg, qq, "fixed_norm")
    except ValueError:
        pass
    else:
        raise AssertionError("re-ranking features must not silently accept a *_norm mode")


class FakeClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.n = 0

    def create(self, **kw):
        self.n += 1
        assert kw["messages"][0]["content"][1]["image_url"]["detail"] == "low"
        content = json.dumps({"probs": [0.9, 0.1, 0.2, 0.1, 0.1], "best": 1, "report": "Panel 1 matches."})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                               usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20))


def test_llm_gate_and_cache(tmp, store):
    cfg = load_config(None, ["llm.enabled=true", "llm.gate=always", "llm.max_calls=3",
                             f"llm.cache={tmp}/cache.json", "dataset.eval_mode=cc"])
    rag = ReIDRAG(store, cfg)
    fake = FakeClient()
    rag.llm._client = fake
    dist, qm, stats = rag.run(use_llm=True, max_llm_queries=6)
    assert stats["llm_calls"] == 3 and fake.n == 3, stats          # budget enforced
    assert stats["prompt_tokens"] == 300
    rag2 = ReIDRAG(store, cfg)
    rag2.llm._client = FakeClient()
    rag2.run(use_llm=True, max_llm_queries=3)
    assert rag2.llm.calls == 0                                       # served from cache
    assert llm_mod.should_call(np.array([0.80, 0.79]), "margin", 0.03)
    assert not llm_mod.should_call(np.array([0.90, 0.70]), "margin", 0.03)


def test_eval_script_and_web(tmp, store, cfg):
    cfgp = os.path.join(tmp, "cfg.yaml")
    import yaml
    cfg["store"]["dir"] = os.path.join(tmp, "store")
    yaml.safe_dump(cfg, open(cfgp, "w"))
    out = os.path.join(tmp, "res.json")
    subprocess.check_call([sys.executable, os.path.join(ROOT, "scripts", "evaluate.py"), "--config", cfgp,
                           "--out", out], cwd=ROOT, stdout=subprocess.DEVNULL)
    rows = json.load(open(out))["rows"]
    assert {r["key"] for r in rows} >= {"A", "B", "G", "F", "Q", "QR"}

    sys.path.insert(0, os.path.join(ROOT, "web"))
    import app as webapp
    webapp.STATE.update(cfg=cfg, store=store, rag=ReIDRAG(store, cfg))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    tmp_res = os.path.join(ROOT, "results", "_test_synthetic.json")
    shutil.copy(out, tmp_res)
    try:
        c = webapp.app.test_client()
        assert c.get("/").status_code == 200
        assert c.get("/pipeline").status_code == 200
        r = c.get("/results")
        assert r.status_code == 200 and b"Quality-gated" in r.data
        qi = int(store.indices("query")[0])
        j = c.get(f"/api/search?q={qi}&k=5&fusion=quality_gated").get_json()
        assert len(j["results"]) == 5 and j["results"][0]["correct"] is not None
        assert c.get(f"/img/{qi}").status_code == 200
    finally:
        os.remove(tmp_res)


def test_toy_loader(tmp):
    cwd = os.getcwd()
    os.chdir(tmp)
    try:
        subprocess.check_call([sys.executable, os.path.join(ROOT, "scripts", "make_toy_dataset.py")],
                              stdout=subprocess.DEVNULL)
        recs = load_dataset("toy", "data/toy")
        assert sum(r["split"] == "query" for r in recs) == 40
        assert sum(r["split"] == "train" for r in recs) == 240
    finally:
        os.chdir(cwd)


if __name__ == "__main__":
    tmp = tempfile.mkdtemp()
    try:
        test_metrics_exact(); print("ok metrics")
        test_rerank_and_index(); print("ok rerank/index")
        store, cfg = test_pipeline_fusion_helps(tmp); print("ok pipeline + fusion")
        test_norm_fusion(); print("ok same-scale fusion")
        test_llm_gate_and_cache(tmp, store); print("ok LLM gate/budget/cache (mocked)")
        test_eval_script_and_web(tmp, store, cfg); print("ok evaluate.py + website routes")
        test_toy_loader(tmp); print("ok toy dataset + loader")
        print("ALL TESTS PASSED")
    finally:
        shutil.rmtree(tmp)
