# Datasets — what the community uses and what this project picks

## Image-based person re-ID (appearance)
| Dataset | IDs | Images | Cameras | Notes |
|---|---|---|---|---|
| Market-1501 | 1,501 | 32,668 | 6 | The default benchmark; near-saturated by modern methods. |
| DukeMTMC-reID | 1,812 | 36,441 | 8 | Withdrawn by its authors; avoid for new papers. |
| CUHK03 | 1,360 | 13,164 | 6 | Labeled / detected variants. |
| MSMT17 | 4,101 | ~126k | 15 | Large, harder; use shortlist re-ranking. |

## Gait recognition (silhouettes)
| Dataset | Setting | Notes |
|---|---|---|
| CASIA-B | Lab, 124 subjects, 11 views | Classic but saturated; overfits shallow models. |
| OU-MVLP | Lab, 10k+ subjects | Large, silhouettes only. |
| Gait3D | In the wild (supermarket), 4,000 IDs | Silhouettes, pose, SMPL. |
| GREW | In the wild, 26k IDs, 128k sequences | Large, unconstrained; needs a licence request. |
| CCPG / CCGait | Cloth-changing gait | Newer cloth-changing gait benchmarks. |

## Cloth-changing video re-ID (both appearance and gait) — **main choice**
| Dataset | IDs | Tracklets | Why |
|---|---|---|---|
| **CCVID** | 226 | 2,856 | RGB tracklets built from a gait dataset (FVG); clothes labels per tracklet; small enough for a modest GPU; gait features are discriminative here. Released with Simple-CCReID. |

### Recommendation for this paper
1. **CCVID** (cloth-changing protocol, `eval_mode: cc`) — the headline experiment, because it is the setting
   where gait + LLM verification have room to help and RGB frames let you derive silhouettes yourself.
2. **Market-1501** — standard image re-ID to show the retriever + gated LLM generalise (no gait).
3. Optional: MSMT17 for scale, Gait3D for a gait-only sanity check (use OpenGait for that).

## Expected folder layouts
```
data/Market-1501-v15.09.15/{bounding_box_train,bounding_box_test,query}/*.jpg
data/MSMT17_V1/{train,test}/... + list_{train,val,query,gallery}.txt
data/CCVID/{session1,session2,session3}/<tracklet>/*.jpg + {train,query,gallery}.txt
data/CCVID_sil/<session>/<tracklet>/*.png      (created by scripts/extract_silhouettes.py)
```
Check each dataset's licence; most require a research-use agreement and forbid redistribution.
