"""The 'generation' stage of the RAG pipeline: an uncertainty-gated, token-budgeted
vision-LLM verifier that (a) re-scores the retrieved top candidates and (b) writes an
identification report grounded in the retrieved evidence (camera, rank, scores).

Token-saving design (this is a contribution you can measure in the paper):
  1. Embeddings are NEVER computed by the API — only by local open-source models.
  2. The LLM is called only for *uncertain* queries (small top-1/top-2 similarity gap).
  3. Query + C candidates are tiled into ONE small montage image (one image per call,
     low-detail mode) instead of C+1 separate images.
  4. Responses are cached on disk by a content hash; a hard `max_calls` budget is enforced.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re

import numpy as np
from PIL import Image, ImageDraw

CELL_W, CELL_H = 96, 192


def load_env(path=None):
    """Load KEY=VALUE lines from a .env file (project root) into os.environ without overriding
    variables that are already set, so OPENAI_API_KEY can live in gaitrag/.env."""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    path = path or os.path.join(root, ".env")
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip().removeprefix("export ").strip(), v.strip().strip("'\""))


def api_key_available():
    load_env()
    return bool(os.environ.get("OPENAI_API_KEY"))


def make_montage(query_path, cand_paths, labels=None):
    imgs = [query_path] + list(cand_paths)
    W = CELL_W * len(imgs)
    canvas = Image.new("RGB", (W, CELL_H + 18), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    for i, p in enumerate(imgs):
        im = Image.open(p).convert("RGB").resize((CELL_W, CELL_H))
        canvas.paste(im, (i * CELL_W, 18))
        tag = "Q" if i == 0 else (labels[i - 1] if labels else str(i))
        d.rectangle([i * CELL_W, 0, (i + 1) * CELL_W - 1, 17], fill=(30, 30, 30) if i == 0 else (90, 90, 90))
        d.text((i * CELL_W + 4, 3), tag, fill=(255, 255, 255))
    return canvas


def should_call(sims_sorted, gate="margin", margin=0.03):
    if gate == "always":
        return True
    if gate == "never" or len(sims_sorted) < 2:
        return False
    return float(sims_sorted[0] - sims_sorted[1]) < margin


PROMPT = """You verify person re-identification results from CCTV crops.
The image shows a QUERY person (panel 'Q') followed by {n} retrieved CANDIDATES (panels 1..{n}).
Retrieval evidence from the vector database:
{evidence}
For each candidate, estimate the probability that it is the SAME person as Q.
Rely on identity cues (body shape, build, hair, shoes, bags, distinctive items, gait posture);
clothes may change across cameras{cc_hint}. Ignore background and lighting.
Return ONLY JSON: {{"probs": [p1, ..., p{n}], "best": <index 1..{n}>, "report": "<2-3 sentence
justification citing panel numbers and the evidence>"}}"""


class LLMVerifier:
    def __init__(self, cfg):
        self.cfg = cfg
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cache_path = cfg.get("cache") or "stores/llm_cache.json"
        self.cache = json.load(open(self.cache_path)) if os.path.exists(self.cache_path) else {}
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI          # imported lazily: optional dependency
            if not api_key_available():
                raise RuntimeError("OPENAI_API_KEY is not set. Export it or put it in gaitrag/.env.")
            self._client = OpenAI()
        return self._client

    def budget_left(self):
        return self.calls < self.cfg.get("max_calls", 200)

    def _save_cache(self):
        os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
        json.dump(self.cache, open(self.cache_path, "w"))

    def verify(self, query_path, cand_paths, evidence_lines, cloth_changing=False):
        """Returns dict(probs=list[float], best=int, report=str, cached=bool) or None."""
        key = hashlib.sha1(json.dumps([query_path, list(cand_paths), evidence_lines,
                                       self.cfg.get("model")]).encode()).hexdigest()
        if key in self.cache:
            return {**self.cache[key], "cached": True}
        if not self.budget_left():
            return None
        n = len(cand_paths)
        buf = io.BytesIO()
        make_montage(query_path, cand_paths).save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode()
        text = PROMPT.format(n=n, evidence="\n".join(evidence_lines),
                             cc_hint=" (this benchmark is cloth-changing)" if cloth_changing else "")
        resp = self.client.chat.completions.create(
            model=self.cfg.get("model", "gpt-4o-mini"),
            messages=[{"role": "user", "content": [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"}}]}],
            max_tokens=220 if self.cfg.get("explain", True) else 80,
            temperature=0,
            response_format={"type": "json_object"},
        )
        self.calls += 1
        if resp.usage:
            self.prompt_tokens += resp.usage.prompt_tokens
            self.completion_tokens += resp.usage.completion_tokens
        out = parse_response(resp.choices[0].message.content, n)
        self.cache[key] = out
        self._save_cache()
        return {**out, "cached": False}

    def usage(self):
        return {"llm_calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens}


def parse_response(txt, n):
    try:
        data = json.loads(txt)
    except Exception:
        m = re.search(r"\{.*\}", txt or "", re.S)
        data = json.loads(m.group(0)) if m else {}
    probs = [float(np.clip(float(p), 0, 1)) for p in (data.get("probs") or [])][:n]
    probs += [0.5] * (n - len(probs))
    best = int(data.get("best", int(np.argmax(probs)) + 1))
    return {"probs": probs, "best": best, "report": str(data.get("report", ""))[:600]}


def blend_scores(sims, probs, blend=0.3):
    """Combine retrieval similarity (rescaled to [0,1] within the shortlist) with LLM probability."""
    s = np.asarray(sims, np.float32)
    rng = s.max() - s.min()
    s01 = (s - s.min()) / rng if rng > 1e-6 else np.full_like(s, 0.5)
    return (1 - blend) * s01 + blend * np.asarray(probs, np.float32)
