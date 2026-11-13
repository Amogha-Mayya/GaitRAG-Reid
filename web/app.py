"""Local results website for GaitRAG-ReID.

  python web/app.py --config configs/market1501.yaml        # then open http://127.0.0.1:7860

Pages
  /          interactive search: pick a query (or upload a crop) -> top-K gallery matches,
             green = correct identity, red = wrong; optional gated LLM verdict + report
  /results   ablation table + CMC curves from results/*.json (written by scripts/evaluate.py)
  /pipeline  the method, problem statement and token-budget design
"""
import argparse
import glob
import io
import json
import os
import random
import sys
import uuid

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from flask import Flask, abort, jsonify, render_template, request, send_file  # noqa: E402
from PIL import Image  # noqa: E402

from reid_rag.config import load_config  # noqa: E402
from reid_rag.llm import api_key_available  # noqa: E402
from reid_rag.pipeline import ReIDRAG, rep_image  # noqa: E402
from reid_rag.store import FeatureStore  # noqa: E402

app = Flask(__name__, template_folder="templates", static_folder="static")
STATE = {"rag": None, "store": None, "cfg": None, "encoder": None, "uploads": {}}


def _bool(v, default=False):
    if v is None:
        return default
    return str(v).lower() in ("1", "true", "yes", "on")


def results_files():
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "*.json"))):
        try:
            out.append(json.load(open(f)))
        except Exception:
            pass
    return out


@app.route("/")
def index():
    store = STATE["store"]
    q_idx = store.indices("query").tolist()
    random.seed(request.args.get("seed", 0, type=int))
    sample = random.sample(q_idx, min(30, len(q_idx)))
    queries = [{"i": i, "pid": store.meta[i]["pid"], "camid": store.meta[i]["camid"]} for i in sample]
    cfg = STATE["cfg"]
    return render_template("index.html", page="search", queries=queries, info=store.info,
                           has_gait=store.gait is not None, llm_on=bool(cfg["llm"].get("enabled")), llm_model=cfg["llm"].get("model"),
                           llm_key=api_key_available(),
                           top_k=cfg["retrieval"]["top_k"], n_gallery=len(store.indices("gallery")))


@app.route("/results")
def results():
    return render_template("results.html", page="results", runs=results_files())


@app.route("/pipeline")
def pipeline():
    return render_template("pipeline.html", page="pipeline")


@app.route("/img/<int:i>")
def img(i):
    store = STATE["store"]
    if i < 0 or i >= len(store.meta):
        abort(404)
    p = rep_image(store.meta[i])
    if not os.path.isabs(p):              # add this
        p = os.path.join(ROOT, p)         # add this
    if not os.path.exists(p):
        abort(404)
    return send_file(p)


@app.route("/upload/<token>")
def upload_img(token):
    data = STATE["uploads"].get(token)
    if data is None:
        abort(404)
    return send_file(io.BytesIO(data), mimetype="image/jpeg")


def _opts():
    a = request.values
    return dict(k=a.get("k", type=int), rerank=_bool(a.get("rerank"), True),
                fusion=a.get("fusion") or None, use_llm=_bool(a.get("llm")),
                force_llm=_bool(a.get("force_llm")))


@app.route("/api/search")
def api_search():
    store, rag = STATE["store"], STATE["rag"]
    i = request.args.get("q", type=int)
    if i is None or i >= len(store.meta) or store.meta[i]["split"] != "query":
        abort(400)
    rec = store.meta[i]
    out = rag.search(store.app[i], q_rec=rec,
                     q_gait=None if store.gait is None else store.gait[i],
                     q_qual=None if store.gait is None else store.gait_quality[i], **_opts())
    out["query"] = {"store_index": i, "pid": rec["pid"], "camid": rec["camid"], "clothes": rec["clothes"],
                    "gait_quality": None if store.gait is None else float(store.gait_quality[i])}
    return jsonify(out)


@app.route("/api/upload", methods=["POST"])
def api_upload():
    f = request.files.get("image")
    if not f:
        abort(400)
    raw = f.read()
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    if STATE["encoder"] is None:
        from reid_rag.encoders import AppearanceEncoder
        STATE["encoder"] = AppearanceEncoder(STATE["cfg"]["appearance"])
    feat = STATE["encoder"].encode_images([im])[0]
    token = uuid.uuid4().hex
    buf = io.BytesIO()
    im.save(buf, format="JPEG")
    STATE["uploads"][token] = buf.getvalue()
    # The LLM stage needs a file on disk for the montage, so uploads are written to a temp file.
    updir = os.path.join(ROOT, "stores", "uploads")
    os.makedirs(updir, exist_ok=True)
    path = os.path.join(updir, f"{token}.jpg")
    with open(path, "wb") as fh:
        fh.write(STATE["uploads"][token])
    q_rec = {"pid": None, "camid": -1, "clothes": None, "paths": [path]}
    out = STATE["rag"].search(feat, q_rec=q_rec, **_opts())
    out["query"] = {"upload": f"/upload/{token}", "pid": None}
    return jsonify(out)


@app.route("/api/status")
def api_status():
    rag = STATE["rag"]
    return jsonify({"llm_enabled": rag.llm is not None, "api_key": api_key_available(),
                    "model": STATE["cfg"]["llm"].get("model"),
                    "usage": rag.llm.usage() if rag.llm else None,
                    "max_calls": STATE["cfg"]["llm"].get("max_calls")})


@app.errorhandler(Exception)
def on_error(e):
    from werkzeug.exceptions import HTTPException
    if isinstance(e, HTTPException):
        return jsonify({"error": e.description}), e.code
    import traceback
    traceback.print_exc()
    return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "default.yaml"))
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    os.chdir(ROOT)
    cfg = load_config(args.config, args.set)
    if cfg["llm"].get("enabled") and not api_key_available():
        print("[warn] llm.enabled=true but OPENAI_API_KEY is not set; LLM requests will return an error.")
    store = FeatureStore.load(cfg["store"]["dir"])
    STATE.update(cfg=cfg, store=store, rag=ReIDRAG(store, cfg))
    print(f"Serving {store.info.get('dataset')} store with {len(store.meta)} records on http://127.0.0.1:{args.port}")
    app.run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
