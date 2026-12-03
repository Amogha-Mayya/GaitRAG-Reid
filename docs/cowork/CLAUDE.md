# CLAUDE.md: update the GaitRAG-ReID paper

You are updating the IEEE-format conference paper "GaitRAG-ReID: Gait-Aware Retrieval-Augmented Person
Re-Identification Under Clothing Changes". New experiments are finished. This file holds everything
you need; the experiment files live on a server you may not be able to open.
Generated 27 Nov 2026 17:08 from `results/*.json` (our numbers) and published papers (others).

## Hard rules
1. Use only numbers written in this file. Never invent, estimate, interpolate or "improve" a number.
2. Do not claim "state of the art", "best", or "outperforms existing methods". Some published methods
   report higher results (see Table VII).
3. Do not drop a row, condition or method because it looks worse. Blur stays in the robustness table.
4. Do not swap the main method after the fact. The main method is same-scale fixed fusion (FN).
5. Keep IEEE conference format and the ethics/privacy statement.
6. If the paper and this file disagree, or something is missing, mark it `[TODO: ...]` and list it for
   the authors. Do not fill gaps from memory.
7. Do not add a reference you have not opened and checked.
8. Finish with a change list: section, old text, new text, and any open TODOs.
9. Column order differs between tables: Table VI is **mAP, R-1, ...**; Tables VII and VIII are
   **R-1, mAP**.

## Main theme
**Strong cloth-changing video re-ID on CCVID, with gait as a second cue that helps on several kinds of
degraded video.**

Headline sentence (use as written, or shorter without changing its meaning):
> On the cloth-changing protocol of CCVID, GaitRAG-ReID reaches 89.7% Rank-1 and 89.7% mAP, higher than
> the results reported for CAL, SEMI, DCR-ReID, ASGL, Wang et al., DIFFER and SapiensID, and below a
> skeleton-based preprint (both measures) and the face-based ReFace (Rank-1).

| Allowed | Not allowed |
|---|---|
| "competitive with recent methods on CCVID" | "better than all existing methods", "state of the art" |
| "higher than" the seven methods named above | that statement without mentioning the higher ones |
| gait helps under low resolution, dim light and grayscale queries | "gait makes re-ID robust to poor video" (blur got worse) |
| gait gives a very small gain on clean video | "adding gait raises Rank-1 from 73.7% to 77.7%" or any large clean-video gain |
| the new gait model is much stronger than the old one | that our gait model is competitive with published gait methods |
| Market-1501 is comparable to earlier strong baselines | that Market-1501 results beat recent methods |
| the VLM stage writes a short report | any claim that the VLM improves accuracy |

## New headline numbers (CCVID cloth-changing, mean of 4 runs)
| | Rank-1 | mAP |
|---|---|---|
| Appearance only (A) | 89.21 | 89.49 |
| Appearance + gait, main method (FN) | 89.69 | 89.73 |
| Gait only (3 runs) | 46.20 | 38.72 |

Gain from gait on clean video: +0.48 Rank-1, +0.24 mAP. It is small; say so.

## What changed in the method
- **Appearance:** CLIP ViT-B/16 (LAION-2B), input 256x128 with interpolated position embedding (no
  padding to a square). Test: 8 frames per tracklet, each averaged with its mirrored copy, then frames
  averaged; 512 numbers per vector. Training: 3000 steps; 8 people with 4 tracklets each, 4 frames from
  different parts of every tracklet encoded and averaged; each person's tracklets drawn from different
  outfits (**uses training outfit labels**); identity loss (label smoothing 0.1) + batch-hard triplet
  loss (margin 0.3); AdamW, learning rate 5e-6 backbone and 5e-4 new layers, weight decay 1e-4, 300
  warm-up steps then cosine decay; flip, shift, colour jitter and random erasing applied identically
  to all frames of a clip; last model used. Market-1501: 6000 steps, 16 people with 4 images each.
- **Gait:** GaitSet-lite is replaced by GaitBase from OpenGait [9], pretrained on CASIA-B, fine-tuned
  on CCVID silhouettes. A ResNet-style network per 64x44 silhouette, max pooling over time, 16
  horizontal parts, 256 numbers per part (4096 per vector), compared by mean cosine similarity of the
  parts; about 7.0 million parameters. Training: 3000 steps; 8 people with 8 tracklets; 30 silhouettes
  per tracklet with random flips and small shifts; part-wise triplet loss (margin 0.2) + cross-entropy
  per part (scale 16, label smoothing 0.1); SGD momentum 0.9, weight decay 5e-4, one-cycle schedule,
  peak learning rate 0.01 (0.1 classifier). Test: all extracted silhouettes (up to 60 per tracklet).
- **Fusion (main):** for each query, standardise the appearance similarities to all gallery items
  (subtract mean, divide by standard deviation), do the same for gait similarities, then
  score = (1 - w) z(s_app) + w z(s_gait), w = 0.4. No labels are used. A query without silhouettes gets a
  zero gait term. Reason: raw GaitBase similarities vary far less than appearance similarities, so raw
  mixing barely used gait. Standardising scores is a known technique: do not present it as new.
- **Quality-gated variant:** same standardised scores with weight w * sqrt(q_query * q_gallery). It is now a
  variant, not the main contribution: on clean video it is practically equal to fixed fusion.
- **Re-ranking:** k-reciprocal over the **whole gallery** (not top 100), k1 = 20, k2 = 6, lambda = 0.3.
  It works on joined feature vectors, so rows B and QR use raw-score fusion; it is not defined for the
  same-scale rule.

## Section by section
| Place | Change |
|---|---|
| Abstract | "lightweight gait network" becomes fine-tuned GaitBase; fusion description becomes same-scale fusion; replace all result sentences with the headline sentence and the degraded-video result |
| I-B contributions | Replace with the bullets below |
| II-B | Delete the "much smaller GaitSet-style network ... light extra signal" sentences; describe GaitBase [9] and cite CASIA-B (Yu, Tan, Tan, ICPR 2006; verify) |
| Table II | Retriever: "a fine-tuned CLIP model for appearance and a fine-tuned GaitBase gait model" |
| Fig. 1, Algorithm 1 | GaitSet-lite to GaitBase; add the standardise step; main weight is fixed w (quality gating optional); remove "top 100" |
| III-B, III-C | Rewrite from "What changed in the method" |
| III-E, III-F, Table III | Quality score and its table now belong to the variant; make same-scale fusion the main rule |
| III-G | Whole-gallery re-ranking, raw-score fusion only |
| III-H | Add: the gate margin (0.03) was set for raw cosine scores; the VLM stage has not been evaluated with the new retriever or the standardised scores |
| III-I | Gait vectors now have 4096 numbers; reword "compact vectors" if needed |
| IV-C | Rewrite training from "What changed". Delete "outfit labels are never used for training" and "each model was trained once". Appearance: 4 runs (Market-1501: 1). CASIA-B gait: 3 runs |
| Table V | Appearance: CLIP ViT-B/16, 256x128, 3000 steps, AdamW, 8 frames. Gait: GaitBase, 4096 numbers, 3000 steps, SGD. Fusion: same-scale, w = 0.4. Re-ranking: whole gallery |
| Table VI, V-A | Use Table VI below; rewrite the three bullets |
| new subsection after V-A | Degraded-video study (below), plus the training ablation |
| Fig. 4 | Redraw from the points below; the y-axis range must change |
| Table VII, V-B | Use Table VII below; delete "3 to 6 points behind" and the "GaitSet-lite reaches 27.1%" paragraph; delete the sentence saying our protocol "also removes same-camera matches" (the evaluation matches the official one) |
| Table VIII, V-C | Use Table VIII below; delete "short and simple, 30 epochs" |
| Table IX, V-D | See "VLM stage" |
| V-E | Use the limitations below |
| VI | Rewrite with the new results; remove "replace GaitSet-lite" from future work |
| Code link | Keep only if the authors confirm the new code has been pushed |

### Contribution bullets
- We arrange cloth-changing re-ID as a retrieval-augmented pipeline: appearance and gait features in a
  vector store, with a VLM that is consulted only for uncertain queries and writes a short report.
- We build a stronger retriever (a video-trained CLIP appearance model and a fine-tuned GaitBase) that
  reaches 89.7% Rank-1 and 89.7% mAP on the cloth-changing protocol of CCVID.
- We study when gait helps: it adds little on clean video, helps on low-resolution, dim and grayscale
  queries, and hurts under heavy motion blur.

## Table VI: ablation on CCVID, cloth-changing (%)
Mean ± sample standard deviation.

| Key | Setting | mAP | R-1 | R-5 | R-10 | R-20 | runs |
|---|---|---|---|---|---|---|---|
| A | Appearance only | 89.49 ± 0.33 | 89.21 ± 0.31 | 90.89 ± 0.44 | 91.37 ± 0.51 | 92.30 ± 0.38 | 4 |
| B | A + re-ranking | 89.59 ± 0.29 | 89.09 ± 0.58 | 90.32 ± 0.49 | 91.49 ± 0.51 | 92.15 ± 0.52 | 4 |
| G | Gait only | 38.72 ± 0.07 | 46.20 ± 0.25 | 62.95 ± 0.43 | 71.46 ± 0.42 | 79.42 ± 0.59 | 3 |
| F | Fixed fusion, raw scores (w = 0.4) | 89.67 ± 0.34 | 89.24 ± 0.28 | 90.92 ± 0.42 | 91.28 ± 0.54 | 92.27 ± 0.37 | 4 |
| Q | Quality-gated fusion, raw scores | 89.61 ± 0.33 | 89.12 ± 0.20 | 90.77 ± 0.29 | 91.25 ± 0.55 | 92.21 ± 0.40 | 4 |
| QR | Q + re-ranking | 89.51 ± 0.24 | 89.09 ± 0.52 | 90.08 ± 0.41 | 91.19 ± 0.36 | 91.94 ± 0.64 | 4 |
| FN | **Same-scale fixed fusion (main method)** | 89.73 ± 0.28 | 89.69 ± 0.29 | 90.74 ± 0.23 | 91.16 ± 0.25 | 92.33 ± 0.40 | 4 |
| QN | Same-scale quality-gated fusion | 89.78 ± 0.29 | 89.66 ± 0.33 | 90.83 ± 0.21 | 91.28 ± 0.30 | 92.39 ± 0.41 | 4 |

Points for V-A: (1) gait adds little on clean video (+0.48 Rank-1); (2) same-scale fusion uses gait
better than raw fusion, by a small margin; (3) quality gating gives no clear clean-video gain; (4)
re-ranking gives no clear change on CCVID.

### Fig. 4 points
| Curve | R-1 | R-5 | R-10 | R-15 | R-20 |
|---|---|---|---|---|---|
| A: appearance only | 89.21 | 90.89 | 91.37 | 91.70 | 92.30 |
| B: A + re-ranking | 89.09 | 90.32 | 91.49 | 92.00 | 92.15 |
| FN: same-scale fixed fusion | 89.69 | 90.74 | 91.16 | 91.88 | 92.33 |
| QN: same-scale quality-gated | 89.66 | 90.83 | 91.28 | 91.97 | 92.39 |
| QR: raw quality-gated + re-ranking | 89.09 | 90.08 | 91.19 | 91.73 | 91.94 |

### Gait models (can be a small table or a paragraph)
| Gait model | Gait-only mAP | Gait-only R-1 | runs |
|---|---|---|---|
| GaitSet-lite (old paper) | 23.05 | 27.10 | 1 |
| GaitBase, CASIA-B weights, not fine-tuned | 26.65 | 35.85 | 1 |
| **GaitBase, CASIA-B weights, fine-tuned on CCVID (used)** | 38.72 ± 0.07 | 46.20 ± 0.25 | 3 |
| GaitBase, OU-MVLP weights, fine-tuned on CCVID | 37.07 | 43.29 | 1 |

### Training ablation (must be reported or summarised honestly)
| Appearance training (row A only) | mAP | R-1 | runs |
|---|---|---|---|
| Old setup: 120 steps, padded 224, 1 frame | 73.57 | 73.74 | 1 |
| Old training script, 3000 steps | 87.92 | 90.05 | 1 |
| New recipe, 120 steps | 84.81 | 84.05 | 1 |
| New recipe, 300 steps | 87.80 | 87.53 | 1 |
| New recipe, 1000 steps | 89.38 | 88.61 | 1 |
| **New recipe, 3000 steps (used)** | 89.49 ± 0.33 | 89.21 ± 0.31 | 4 |
| New recipe, 1 training frame per tracklet | 86.14 | 86.69 | 1 |
| New recipe, no outfit labels in batch sampling | 88.61 ± 0.25 | 88.55 ± 0.29 | 4 |
| New recipe, no flip at test | 89.64 | 89.09 | 1 |

**Most of the improvement over the old paper comes from longer training:** the old script run for 3000
steps already reaches 87.92 mAP and 90.05 R-1. Do not credit the whole gain to the new recipe.
Without outfit labels in sampling: 88.61 mAP, 88.55 R-1.

## Degraded-video study (new)
Setup text: only the 834 query tracklets are damaged; the gallery stays clean; no model is retrained;
silhouettes are extracted again from the damaged frames. Damage: low resolution = width and height
reduced to 1/4 and enlarged back (bilinear); dim light = pixel values times 0.25; motion blur = mean of
15 horizontal neighbouring pixels; grayscale = colour removed. Frames are small (a sample of 40
tracklets had widths 48 to 128 pixels), so low resolution and blur are severe. Pass rule, fixed before
the damaged-video runs: Rank-1 of FN above appearance only in all 4 runs and at least 1.0 point higher
on average. A = appearance only, FN = main method. Appearance: 4 runs; gait: one model.

| Query video | A Rank-1 | FN Rank-1 | Change | A mAP | FN mAP | Change | Runs where Rank-1 rose | Pass rule |
|---|---|---|---|---|---|---|---|---|
| Clean (control) | 89.21 ± 0.31 | 89.69 ± 0.29 | +0.48 | 89.49 ± 0.33 | 89.73 ± 0.28 | +0.24 | 3 of 4 | not judged |
| Low resolution | 77.19 ± 1.42 | 78.48 ± 1.54 | +1.29 | 76.83 ± 1.52 | 77.98 ± 1.10 | +1.15 | 4 of 4 | pass |
| Dim light | 83.12 ± 1.03 | 85.52 ± 0.94 | +2.40 | 83.66 ± 0.91 | 84.39 ± 1.10 | +0.72 | 4 of 4 | pass |
| Grayscale | 69.60 ± 0.65 | 73.32 ± 0.91 | +3.72 | 70.89 ± 0.29 | 74.94 ± 0.43 | +4.04 | 4 of 4 | pass |
| Motion blur | 69.90 ± 1.24 | 67.69 ± 1.09 | -2.22 | 68.80 ± 1.48 | 65.86 ± 1.29 | -2.95 | 0 of 4 | fail |

Rank-1, every method:

| Method | Clean (control) | Low resolution | Dim light | Grayscale | Motion blur |
|---|---|---|---|---|---|
| Appearance only | 89.21 ± 0.31 | 77.19 ± 1.42 | 83.12 ± 1.03 | 69.60 ± 0.65 | 69.90 ± 1.24 |
| Gait only (one gait model) | 46.40 | 10.19 | 26.62 | 29.50 | 0.60 |
| Raw fixed | 89.24 ± 0.28 | 78.69 ± 1.75 | 83.75 ± 1.05 | 70.68 ± 0.65 | 70.26 ± 1.01 |
| Raw quality-gated | 89.12 ± 0.20 | 77.73 ± 1.68 | 83.57 ± 1.20 | 70.68 ± 0.69 | 69.99 ± 1.20 |
| Same-scale fixed (main) | 89.69 ± 0.29 | 78.48 ± 1.54 | 85.52 ± 0.94 | 73.32 ± 0.91 | 67.69 ± 1.09 |
| Same-scale quality-gated | 89.66 ± 0.33 | 78.87 ± 1.27 | 85.73 ± 1.13 | 73.23 ± 0.93 | 69.12 ± 0.94 |

mAP, every method:

| Method | Clean (control) | Low resolution | Dim light | Grayscale | Motion blur |
|---|---|---|---|---|---|
| Appearance only | 89.49 ± 0.33 | 76.83 ± 1.52 | 83.66 ± 0.91 | 70.89 ± 0.29 | 68.80 ± 1.48 |
| Gait only (one gait model) | 38.66 | 9.39 | 24.38 | 25.42 | 1.44 |
| Raw fixed | 89.67 ± 0.34 | 78.09 ± 1.50 | 84.22 ± 0.92 | 72.00 ± 0.28 | 68.95 ± 1.39 |
| Raw quality-gated | 89.61 ± 0.33 | 77.19 ± 1.55 | 84.16 ± 0.91 | 71.79 ± 0.32 | 68.84 ± 1.46 |
| Same-scale fixed (main) | 89.73 ± 0.28 | 77.98 ± 1.10 | 84.39 ± 1.10 | 74.94 ± 0.43 | 65.86 ± 1.29 |
| Same-scale quality-gated | 89.78 ± 0.29 | 78.22 ± 1.38 | 84.67 ± 1.12 | 74.90 ± 0.43 | 67.41 ± 1.32 |

Silhouette failures: no silhouette for 407 of 834 queries under blur and 104 under low
resolution (0 dim, 0 grayscale).

Text to use: "Adding gait improved accuracy under low resolution, dim light and loss of colour, but
reduced it under heavy motion blur, where silhouette extraction often failed." Also report that under
blur the quality-gated variant changed Rank-1 by -0.78 points (a secondary observation, so do not
turn it into a headline). Under blur the raw-score fusions did not lose Rank-1; show the full table.

## Table VII: CCVID, cloth-changing (%): R-1 then mAP
Keep the existing gait-recognition and video re-ID rows (GaitNet, GaitSet, ResNet-50, I3D, Non-Local,
TCLNet, AP3D) as printed in the paper. Add a backbone/note column or footnotes.

| Method | Input cues | R-1 | mAP | Note | Source to check |
|---|---|---|---|---|---|
| CAL [7] | RGB + clothes labels | 81.7 | 79.6 | in paper | [7] |
| SEMI [19] | RGB + 3D shape | 82.5 | 81.9 | in paper | [19] |
| DCR-ReID [18] | RGB | 83.6 | 81.4 | in paper | [18] |
| ASGL [20] | RGB + shape + gait | 83.9 | 82.2 | in paper | arXiv 2402.03716 |
| DIFFER (new) | RGB (+ text in training) | 87.9 | 87.4 | EVA02-CLIP-L; CCVID turned into images, so protocol differs | arXiv 2503.22912 |
| Wang et al. [21] (new row) | appearance + gait | 88.1 | 84.5 | column order confirmed: their table lists mAP first | arXiv 2211.11165, Table 3 |
| SapiensID (new) | RGB body | 88.72 | 72.22 | trained on WebBody4M, not on CCVID; check column pairing in the PDF | arXiv 2504.04708, Table 1(b) |
| ReFace (new) | face | 90.5 | not reported | 2022; find the original reference | listed in arXiv 2402.03716, Table 2 |
| Skeleton dynamics (new) | skeleton | 92.7 | 94.7 | preprint; with re-ranking and voting over clip segments (54.8 / 30.2 without) | arXiv 2503.10759 |
| **Ours, gait only** | silhouette | 46.20 | 38.72 | 3 runs | this work |
| **Ours, appearance only** | RGB | 89.21 | 89.49 | CLIP ViT-B/16, LAION-2B; 4 runs | this work |
| **Ours, appearance + gait** | RGB + silhouette | 89.69 | 89.73 | same; 4 runs | this work |

V-B must say: higher than the seven named methods; lower than ReFace (R-1) and the skeleton preprint;
our backbone is larger and pretrained on far more data than the ResNet-50 methods; evaluation details
differ between papers, so comparisons are approximate. Gait only remains well below published gait
results (GaitSet 71.0 / 62.1 in the existing table). The VCLIP paper (Hill et al., WACV 2025) reports
CCVID results that were not checked: add `[TODO]` for the authors to read it.

## Table VIII: Market-1501 (%): R-1 then mAP
| Method | Backbone | R-1 | mAP | Note |
|---|---|---|---|---|
| BoT [3] | ResNet-50 | 94.5 | 85.9 | in paper |
| OSNet [15] | OSNet | 94.8 | 84.9 | in paper |
| TransReID [16] | ViT-B/16 | 95.2 | 88.9 | in paper |
| CLIP-ReID [4] | ViT-B/16 | 95.4 | 90.5 | in paper |
| SOLIDER (new) | Swin-B | 96.9 | 93.9 | without re-ranking; github.com/tinyvision/SOLIDER-REID |
| PromptSG (new) | ViT-B/16 | 97.0 | 94.6 | taken from the table in arXiv 2604.22190; verify in the original paper |
| PersonViT (new) | ViT-B/16 | 97.6 | 95.0 | arXiv 2408.05398; re-ranking not stated |
| **Ours, appearance only (A)** | ViT-B/16 (CLIP) | 93.82 | 86.98 | 1 run |
| **Ours, A + re-ranking (B)** | ViT-B/16 (CLIP) | 94.39 | 93.33 | 1 run; do not compare with rows without re-ranking |

Old values being replaced: A 87.05 / 66.72, B 88.12 / 74.06.
V-C must say: without re-ranking our mAP is above BoT and OSNet but Rank-1 is below them, and both are
below recent methods. Gait is not used on this dataset.

## VLM stage
- The old claim "tried only once, on the first 50 queries" is wrong. 50-query pilot: Rank-1
  38.00 to 40.00. Four 300-query runs: Rank-1 68.67 without the VLM and 68.67 to 69.00 with it. All used
  the **old** retriever.
- These runs have a flaw: candidates that the cloth-changing protocol ignores were not removed before
  the VLM saw them, and the prompt shows the VLM the search rank and score. They cannot show whether
  the VLM helps.
- Recommended: remove Table IX and the accuracy discussion; state that the VLM produces a report and
  that its accuracy and the correctness of its reports are not evaluated in this work. If the authors
  prefer to keep the pilot, state the retriever used and the flaw. Ask them.

## Limitations (V-E)
- The training setup and the same-scale fusion rule were chosen after looking at CCVID test scores,
  since CCVID has no separate validation split; results may be slightly optimistic.
- The appearance backbone is large and pretrained on LAION-2B.
- Gait adds little on clean video and gait alone is weak compared with published gait methods.
- Degraded video was simulated, on the query side only; under heavy motion blur gait lowered accuracy.
- Market-1501 was trained once; recent methods report higher results.
- CCVID is a controlled scene; real street video, occlusion and short clips were not tested.
- The VLM stage is not evaluated.

## Questions for the authors (list these when you finish)
1. Has the new code been pushed to the repository named in the paper?
2. Keep or remove the VLM pilot table?
3. What does VCLIP report on CCVID cloth-changing?
4. Has the guide approved the changed main claim?
