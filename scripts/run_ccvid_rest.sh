#!/usr/bin/env bash
# Waits for silhouette extraction to finish, then: train gait -> build index -> evaluate.
# Usage: GPU=7 bash scripts/run_ccvid_rest.sh
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
export CUDA_VISIBLE_DEVICES=${GPU:-7}
while pgrep -f "scripts/extract_silhouettes.py" >/dev/null; do sleep 60; done
echo "[$(date)] extraction finished; filling any gaps"
$PY scripts/extract_silhouettes.py --config configs/ccvid.yaml --out data/CCVID_sil || exit 1
while [ ! -f checkpoints/clip_reid_ccvid.pt ] || pgrep -f "scripts/finetune_appearance.py" >/dev/null; do sleep 30; done
$PY scripts/train_gait.py --config configs/ccvid.yaml --epochs 60 || exit 1
$PY scripts/build_index.py --config configs/ccvid.yaml || exit 1
$PY scripts/evaluate.py --config configs/ccvid.yaml || exit 1
echo "[$(date)] CCVID pipeline DONE"
