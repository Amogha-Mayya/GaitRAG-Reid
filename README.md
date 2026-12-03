# GaitRAG-ReID

**Retrieval-augmented person re-identification that combines appearance and gait, with an optional vision-LLM verifier for uncertain matches.**

Appearance-based re-identification weakens when people change clothes or when video quality drops.
GaitRAG-ReID treats re-identification as a retrieval problem: local encoders describe how a person *looks*
and how they *walk*, a vector store retrieves the closest gallery entries, and a vision-language model can
optionally check the shortlist and explain the decision.

- **Local retrieval.** All embeddings are computed on your own GPU and use no API tokens.
- **Appearance and gait.** A CLIP ViT-B/16 appearance encoder and a silhouette-based gait encoder (GaitBase or the lightweight GaitSet-lite).
- **Several fusion rules.** Fixed, silhouette-quality-gated, and same-scale (per-query z-scored) fusion.
- **Budgeted LLM stage.** Optional, with an uncertainty gate, a hard call limit and an on-disk cache.
- **Web demo.** Search the gallery and browse results and CMC curves in the browser.

## Contents

[Demo](#demo) · [Pipeline](#pipeline) · [Results](#results) · [Installation](#installation) · [Quick start](#quick-start) ·
[Reproducing the experiments](#reproducing-the-experiments) · [LLM verifier](#llm-verifier-optional) ·
[Web demo](#web-demo) · [Repository layout](#repository-layout) · [Limitations](#limitations)

## Demo

![Search page of the web demo: one CCVID query and its top 10 gallery matches, nine correct](results/gaitrag.png)

One example search on CCVID with quality-gated fusion and re-ranking. Nine of the top 10 matches are the same
person as the query (green), including ranks 7 to 9 in different clothing; rank 10 is a different person (red).
Cards are ordered after re-ranking, while `s` is the fused similarity before it. Unlike the cloth-changing
evaluation, the demo also keeps matches in the same outfit. A single example is not a measure of accuracy.

## Pipeline

```mermaid
flowchart LR
    Q[Query image or tracklet] --> A[Appearance encoder<br/>CLIP ViT-B/16]
    Q --> G[Gait encoder<br/>GaitBase on silhouettes]
    A --> S[(Gallery vector store)]
    G --> S
    S --> F[Score fusion]
    F --> R[k-reciprocal<br/>re-ranking]
    R --> U{Uncertain?}
    U -- no --> O[Ranked matches]
    U -- yes, if enabled --> L[Vision-LLM verifier]
    L --> O
```

| Stage | What it does | Code |
|---|---|---|
| Encode | Appearance and gait embeddings; DeepLabV3 extracts silhouettes from RGB frames | [`encoders.py`](reid_rag/encoders.py), [`gait.py`](reid_rag/gait.py) |
| Retrieve | FAISS inner-product index (NumPy fallback) with identity, camera and clothing metadata | [`store.py`](reid_rag/store.py) |
| Fuse | Combines appearance and gait similarity | [`fusion.py`](reid_rag/fusion.py) |
| Re-rank | k-reciprocal re-ranking (Zhong et al., CVPR 2017) | [`rerank.py`](reid_rag/rerank.py) |
| Verify | Optional LLM check of the top candidates, with a short written report | [`llm.py`](reid_rag/llm.py) |

## Results

All values are percentages. Raw outputs, including Rank-10, Rank-20 and CMC curves, are in [`results/`](results/).

### CCVID, cloth-changing protocol

834 queries, 1,074 gallery tracklets. Mean ± sample standard deviation over 4 appearance-model seeds.
Unless noted, one fine-tuned GaitBase model is used and the gait weight is 0.4.

| Method | mAP | Rank-1 | Rank-5 |
|---|---|---|---|
| Gait only (3 gait seeds) | 38.72 ± 0.07 | 46.20 ± 0.25 | 62.95 ± 0.43 |
| Appearance only | 89.49 ± 0.33 | 89.21 ± 0.31 | 90.89 ± 0.44 |
| Appearance + re-ranking | 89.59 ± 0.29 | 89.09 ± 0.58 | 90.32 ± 0.49 |
| Fixed fusion | 89.67 ± 0.34 | 89.24 ± 0.28 | **90.92 ± 0.42** |
| Quality-gated fusion | 89.61 ± 0.33 | 89.12 ± 0.20 | 90.77 ± 0.29 |
| Quality-gated fusion + re-ranking | 89.51 ± 0.24 | 89.09 ± 0.52 | 90.08 ± 0.41 |
| Same-scale fixed fusion † | 89.73 ± 0.28 | **89.69 ± 0.29** | 90.74 ± 0.23 |
| Same-scale quality-gated fusion † | **89.78 ± 0.29** | 89.66 ± 0.33 | 90.83 ± 0.21 |

† Same-scale fusion was added after clean CCVID test scores had been seen, because CCVID has no separate validation split.

**On clean video, gait adds very little** once the appearance model is strong: under 0.5 points of Rank-1 and
0.3 points of mAP.

### Damaged query video

Only the query frames are degraded; the gallery stays clean and no model is retrained. The table shows Rank-1,
comparing appearance only with same-scale fixed fusion †.

| Query condition | Appearance only | With gait | Change |
|---|---|---|---|
| Clean (control) | 89.21 ± 0.31 | 89.69 ± 0.29 | +0.48 |
| Grayscale | 69.60 ± 0.65 | 73.32 ± 0.91 | **+3.72** |
| Dim (brightness × 0.25) | 83.12 ± 1.03 | 85.52 ± 0.94 | **+2.40** |
| Low resolution (1/4 size) | 77.19 ± 1.42 | 78.48 ± 1.54 | **+1.29** |
| Horizontal motion blur (15 px) | 69.90 ± 1.24 | 67.69 ± 1.09 | **−2.22** |

Gait helps under grayscale, dim light and low resolution, but **hurts under motion blur**, where silhouette
extraction fails for 407 of the 834 queries.

### Market-1501, appearance only

3,368 queries, single training run.

| Method | mAP | Rank-1 | Rank-5 |
|---|---|---|---|
| Appearance only | 86.98 | 93.82 | 97.95 |
| Appearance + full k-reciprocal re-ranking | 93.33 | 94.39 | 97.54 |

### Earlier baseline

The first-version configuration ([`configs/ccvid.yaml`](configs/ccvid.yaml): shorter appearance training and
GaitSet-lite) reaches 74.47 mAP / 77.70 Rank-1 with quality-gated fusion
([`results/ccvid.json`](results/ccvid.json)). Much of the later improvement comes from longer appearance
training: the original training script run for 3,000 steps instead of 120 already reaches 87.92 mAP / 90.05 Rank-1 (one run).

## Installation

Tested with Python 3.10 and PyTorch 2.5.1 (CUDA 12.1).

```bash
git clone https://github.com/Amogha-Mayya/GaitRAG-Reid.git
cd GaitRAG-Reid
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # match your CUDA version
pip install -r requirements.txt
python tests/test_core.py          # prints ALL TESTS PASSED
```

## Quick start

Run the whole pipeline on a small synthetic dataset. This checks the installation; its scores are not meaningful.

```bash
python scripts/make_toy_dataset.py
python scripts/build_index.py --config configs/toy.yaml
python scripts/evaluate.py    --config configs/toy.yaml
python web/app.py             --config configs/toy.yaml     # open http://127.0.0.1:7860
```

## Reproducing the experiments

Datasets and trained weights are not included. [`docs/DATASETS.md`](docs/DATASETS.md) describes the expected
folder layout. Gait fine-tuning also needs the official OpenGait CASIA-B checkpoint `GaitBase_DA-60000.pt`.

### CCVID

```bash
# 1. Extract silhouettes
python scripts/extract_silhouettes.py --config configs/ccvid.yaml --out data/CCVID_sil

# 2. Train the appearance and gait encoders
python scripts/finetune_appearance_v2.py --config configs/ccvid_v2.yaml --seed 0 \
    --out checkpoints/clip_reid_ccvid_v2_s0.pt
python scripts/train_gaitbase.py --config configs/ccvid_v2.yaml \
    --pretrained /path/to/GaitBase_DA-60000.pt --out checkpoints/gaitbase_ccvid.pt

# 3. Build the gallery index and evaluate
python scripts/build_index.py --config configs/ccvid_v2.yaml
python scripts/evaluate.py    --config configs/ccvid_v2.yaml --out results/ccvid_v2_s0.json
python scripts/evaluate.py    --config configs/ccvid_v2.yaml --norm --out results/fusion_norm/ccvid_v2_s0.json
```

For appearance seeds 1 to 3, change `--seed` and the output names, and add
`--set appearance.checkpoint=checkpoints/clip_reid_ccvid_v2_s1.pt store.dir=stores/ccvid_v2_s1`
to the indexing and evaluation commands.

### Damaged-video test

This needs the four appearance indexes (`stores/ccvid_v2_s0` to `s3`) and three gait checkpoints
(`gaitbase_ccvid.pt`, `gaitbase_ccvid_s1.pt`, `gaitbase_ccvid_s2.pt`).

```bash
python scripts/robustness_eval.py gallery
for c in clean lowres dim blur gray; do
    python scripts/robustness_eval.py query    --condition $c
    python scripts/robustness_eval.py evaluate --condition $c
done
```

### Market-1501

```bash
python scripts/finetune_appearance_v2.py --config configs/market1501_v2.yaml --iters 6000 --p 16 \
    --out checkpoints/clip_reid_market_v2.pt
python scripts/build_index.py --config configs/market1501_v2.yaml
python scripts/evaluate.py    --config configs/market1501_v2.yaml --out results/market1501_v2.json
```

### Earlier baseline

```bash
python scripts/finetune_appearance.py --config configs/ccvid.yaml --out checkpoints/clip_reid_ccvid.pt
python scripts/train_gait.py          --config configs/ccvid.yaml --epochs 60
python scripts/build_index.py         --config configs/ccvid.yaml
python scripts/evaluate.py            --config configs/ccvid.yaml
```

Any configuration value can be overridden on the command line with `--set section.key=value`.

## LLM verifier (optional)

When the top matches are close together, the query and its best candidates are tiled into a single
low-detail image and sent to a vision-language model with the retrieval evidence. The model returns a
same-person probability for each candidate and a short report. Retrieval never depends on it.

```bash
cp .env.example .env               # add your OPENAI_API_KEY; .env is git-ignored
python scripts/evaluate.py --config configs/ccvid.yaml --llm --llm-queries 200
python web/app.py          --config configs/ccvid.yaml --set llm.enabled=true
```

Cost is controlled under `llm:` in [`configs/default.yaml`](configs/default.yaml):

| Key | Effect |
|---|---|
| `enabled` | Off by default |
| `gate`, `margin` | With `gate: margin`, call only when the top-1 / top-2 similarity gap is below `margin` |
| `candidates` | Number of candidates placed in the single image |
| `max_calls` | Hard limit on calls per run |
| `cache` | File of stored responses, so repeated queries are not billed again |

**Current evidence does not show an accuracy gain.** On the first 300 CCVID queries with the earlier
baseline, Rank-1 was 68.67 without the verifier and 68.67 to 69.00 with it. These runs are also not a fair test:
the candidates sent to the model are not first filtered by the cloth-changing protocol. Treat this stage as an
explanation tool.

## Web demo

```bash
python web/app.py --config configs/ccvid_v2.yaml    # open http://127.0.0.1:7860
```

| Page | Shows |
|---|---|
| Search | Pick a query or upload a crop; view the top matches, scores and the optional LLM report |
| Results | Ablation tables and CMC curves from `results/*.json` |
| Method | The pipeline and the LLM token budget |

## Repository layout

```
reid_rag/     core library: datasets, encoders, gait, vector store, fusion, re-ranking, LLM, metrics
scripts/      silhouette extraction, training, indexing, evaluation, robustness test
configs/      default and per-dataset YAML configurations
web/          Flask demo
tests/        CPU tests on synthetic features
results/      evaluation outputs (JSON)
docs/         dataset notes
```

## Limitations

- Gait alone is much weaker than appearance on CCVID.
- The benefit of fusion depends on the type of video damage and can be negative.
- CCVID has no validation split; see the note marked † above.
- Market-1501 results come from one training run.
- The LLM verifier has not been shown to improve accuracy.

## Acknowledgements

This project builds on [OpenCLIP](https://github.com/mlfoundations/open_clip),
[OpenGait](https://github.com/ShiqiYu/OpenGait) (GaitBase, Fan et al., CVPR 2023),
[FAISS](https://github.com/facebookresearch/faiss), the CCVID dataset released with
[Simple-CCReID](https://github.com/guxinqian/Simple-CCReID), and k-reciprocal re-ranking (Zhong et al., CVPR 2017).

## License

No license has been chosen yet. Please contact the repository owner before reusing or redistributing the code.
Each dataset is subject to its own terms of use.
