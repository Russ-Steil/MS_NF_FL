#!/usr/bin/env bash
# on ophlappc10 — UCD local (single-site) training with the federated pipeline
#
# Uses the same cache as cache_images_ucd.sh. Build it first if it does not
# exist yet; train_local.py refuses a cache whose crop or image size does not
# match the site.
#
# Up to 50 epochs. The first 5 are a linear LR warm-up and are not eligible as
# the best checkpoint; after that, training stops early after 15 epochs without
# a new best val AUC. The best checkpoint is then scored on test with
# inference.py (output in runs/local/ucd/<trial-tag>/inference_test/).
#
# Learning rate is 1e-4 for both backbones, lower than the federated run's
# (retfound 1e-3, resnet 5e-4): single-site training peaked at epoch 1 at the
# federated rates.
set -euo pipefail
cd "$(dirname "$0")"

# # retfound (ViT-L/16 at 224x448)
# uv run --frozen python train_local.py \
#   --site ucd \
#   --data-path /data/giacomo/Hereditary_MS/data/MS_cohort_non_MS_ctrls \
#   --cache-path /data/giacomo/Hereditary_MS/data/MS_cohort_non_MS_ctrls/cache/ucd_512 \
#   --backbone retfound \
#   --retfound-weights /data/russ/weights/retfound_oct.safetensors \
#   --retfound-lr 3e-5 \
#   --epochs 20 \
#   --patience 6 \
#   --warmup-epochs 4 \
#   --batch-size 4 \
#   --trial-tag local_ucd_retfound \
#   --gpu-index 0

# resnet50
uv run --frozen python train_local.py \
  --site ucd \
  --data-path /data/giacomo/Hereditary_MS/data/MS_cohort_non_MS_ctrls \
  --cache-path /data/giacomo/Hereditary_MS/data/MS_cohort_non_MS_ctrls/cache/ucd_512 \
  --backbone resnet \
  --lr 1e-4 \
  --epochs 50 \
  --patience 6 \
  --warmup-epochs 4 \
  --batch-size 4 \
  --trial-tag local_ucd_resnet \
  --gpu-index 0