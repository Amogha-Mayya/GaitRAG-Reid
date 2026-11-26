# GaitRAG-ReID

**Retrieval-augmented person re-identification with appearance + gait fusion and an uncertainty-gated vision-LLM verifier.**

Person re-ID is a retrieval problem, and appearance-only retrievers break down when people change clothes.
GaitRAG-ReID combines cheap, fully local retrieval (CLIP appearance + silhouette-based gait) with an
expensive vision-LLM that is called *only* when the retriever is unsure, under a hard token budget.

```
query ─► local encoders (CLIP / OSNet + GaitSet-lite) ─► FAISS top-K ─► quality-gated fusion
      ─► k-reciprocal re-ranking ─► [ambiguous?] ─► LLM verifies 1 montage + retrieved evidence
      ─► final ranking + grounded report ─► web demo
```

## Highlights

- **Zero-token embeddings.** All encoders run locally on your GPU; the API is never used for retrieval.
- **Quality-gated gait fusion.** Gait similarity is weighted by per-tracklet silhouette quality, so noisy
  silhouettes cannot hurt a good appearance match.
- **Uncertainty-gated LLM verifier.** The vision-LLM is invoked only when the top-1/top-2 margin is small.
  The query and its candidates are tiled into **one** low-detail image per call, with a hard call cap and a cache.
- **Grounded explanations.** The verifier returns per-candidate same-identity probabilities and a short report
  citing the retrieved evidence (cameras, similarities, silhouette quality).
- **Web demo.** Flask app with an interactive search page, results/CMC viewer, and a method page.

## Results

Reported by `scripts/evaluate.py`; raw numbers are in [`results/`](results/).

**CCVID (cloth-changing protocol, 834 queries, 1,074 gallery)**

| Setting | mAP | Rank-1 | Rank-5 |
|---|---|---|---|
| Appearance only (fine-tuned CLIP ViT-B/16) | 73.6 | 73.7 | 79.6 |
| + k-reciprocal re-ranking | 73.6 | 71.5 | 75.7 |
| Gait only (GaitSet-lite) | 23.0 | 27.1 | 51.7 |
| Fixed fusion (w = 0.4) | 73.6 | 77.2 | 86.2 |
| **Quality-gated fusion** | 74.5 | **77.7** | 86.2 |
| **Quality-gated fusion + re-ranking** | **76.5** | 75.4 | 79.4 |

**Market-1501 (appearance only, 3,368 queries):** mAP 66.7 / Rank-1 87.1, and mAP 74.1 / Rank-1 88.1 with re-ranking.

**LLM verifier (small pilot, first 50 CCVID queries):** 27 LLM calls (about 88k tokens in total) moved Rank-1 from
38.0 to 40.0 and mAP from 41.4 to 41.5. This is a 50-query pilot, so treat it as a demonstration of the
token-budget mechanism rather than evidence of a significant gain.

Note that quality-gated fusion improves Rank-1 by about 4 points over appearance alone, while re-ranking
raises mAP but can lower Rank-1/5 on CCVID.

## Installation

```bash
git clone https://github.com/Amogha-Mayya/GaitRAG-Reid.git
cd GaitRAG-Reid
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
pip install -r requirements.txt
python tests/test_core.py        # CPU-only checks; should print ALL TESTS PASSED
```

## Quick start (synthetic data, 5 minutes)

```bash
python scripts/make_toy_dataset.py
python scripts/build_index.py --config configs/toy.yaml
python scripts/evaluate.py    --config configs/toy.yaml
python web/app.py             --config configs/toy.yaml     # http://127.0.0.1:7860
```

The toy dataset is for smoke-testing only and is not meaningful for evaluation.

## Experiments

Datasets are not included. See [`docs/DATASETS.md`](docs/DATASETS.md) for download and layout instructions.

### Market-1501 (image re-ID)

```bash
python scripts/finetune_appearance.py --config configs/market1501.yaml --epochs 30 --out checkpoints/clip_reid_market.pt
python scripts/build_index.py --config configs/market1501.yaml
python scripts/evaluate.py    --config configs/market1501.yaml
```

Zero-shot also works (`--set appearance.checkpoint=null`) but is much less accurate.

### CCVID (cloth-changing video, appearance + gait)

```bash
python scripts/extract_silhouettes.py --config configs/ccvid.yaml --out data/CCVID_sil
python scripts/finetune_appearance.py --config configs/ccvid.yaml --out checkpoints/clip_reid_ccvid.pt
python scripts/train_gait.py          --config configs/ccvid.yaml --epochs 60
python scripts/build_index.py         --config configs/ccvid.yaml
python scripts/evaluate.py            --config configs/ccvid.yaml
```

### Stronger encoders (`*_v2` configs)

CLIP ViT-B/16 at 256x128 and a GaitBase gait branch fine-tuned from OpenGait's CASIA-B checkpoint
(`GaitBase_DA-60000.pt`, from the OpenGait model zoo). Re-ranking in these configs is the full
k-reciprocal version (`rerank_mode: global`).

```bash
python scripts/finetune_appearance_v2.py --config configs/ccvid_v2.yaml --seed 0 --out checkpoints/clip_reid_ccvid_v2_s0.pt
python scripts/train_gaitbase.py --config configs/ccvid_v2.yaml --pretrained /path/to/GaitBase_DA-60000.pt --out checkpoints/gaitbase_ccvid.pt
python scripts/build_index.py    --config configs/ccvid_v2.yaml
python scripts/evaluate.py       --config configs/ccvid_v2.yaml --out results/ccvid_v2_s0.json
# repeat seeds: --seed N, a matching --out, and --set appearance.checkpoint=... store.dir=...

python scripts/finetune_appearance_v2.py --config configs/market1501_v2.yaml --iters 6000 --p 16 --out checkpoints/clip_reid_market_v2.pt
python scripts/build_index.py --config configs/market1501_v2.yaml
python scripts/evaluate.py    --config configs/market1501_v2.yaml --out results/market1501_v2.json
```

### Optional LLM stage

Copy `.env.example` to `.env` and set your OpenAI key (the file is git-ignored), or export `OPENAI_API_KEY`.

```bash
python scripts/evaluate.py --config configs/ccvid.yaml --llm --llm-queries 200
python web/app.py          --config configs/ccvid.yaml --set llm.enabled=true
```

Token controls live under `llm:` in [`configs/default.yaml`](configs/default.yaml):

| Key | Effect |
|---|---|
| `gate: margin`, `margin` | Call the LLM only when the top-1/top-2 similarity gap is below `margin` |
| `candidates` | Query + C candidates are tiled into one image, sent in low-detail mode |
| `max_calls` | Hard cap on calls per run |
| `cache` | Repeated queries cost nothing |
| `enabled: false` | Run everything with zero API usage |

Every run logs exact prompt and completion tokens. Check current OpenAI pricing for your chosen model before large runs.

Any config key can be overridden from the command line with `--set a.b=value`.

## Web demo

`python web/app.py --config <cfg>` serves http://127.0.0.1:7860 with three pages:

- **Search**: pick a query (or upload a crop) and see the top-K with correct/incorrect borders, scores, LLM probabilities and the report.
- **Results**: ablation table and CMC curves from `results/*.json`.
- **Method**: pipeline and token-budget explanation.

## Repository layout

```
reid_rag/   datasets, encoders, gait, store (FAISS), fusion, rerank, llm, metrics, pipeline
scripts/    build_index, evaluate, finetune_appearance, train_gait, extract_silhouettes, make_toy_dataset
web/        Flask app and templates
configs/    default + per-dataset configs
docs/       dataset notes
tests/      CPU tests on synthetic features
results/    evaluation outputs (JSON)
```

## Hardware notes

- CLIP ViT-B/16 fine-tuning: batch 64 with AMP fits in about 10–12 GB; use `--p 8 --k 4` on 6–8 GB cards.
- GaitSet-lite is small (about 3M parameters) and trains on 6 GB.
- Indexing Market-1501 (about 16k gallery + 3.4k query images) is a single pass.

## Limitations

- Gait-only accuracy on CCVID is modest; gait helps as a complementary, clothing-invariant signal rather than on its own.
- The LLM stage is evaluated on a small query subset; larger-scale evaluation is future work.
- Datasets and trained weights are not distributed with this repository.

## License

No license has been chosen yet. Add a `LICENSE` file before reusing or redistributing this code.
