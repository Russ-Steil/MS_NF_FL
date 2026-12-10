#!/usr/bin/env bash
# on the UniPD cluster — score the CU Anschutz-only models on the UniPD test set
#
# Put anschutz_local_2_padova_inference.py next to inference.py in the MS_NF_FL
# checkout (flwr branch) and run this from there, inside a SLURM job on a GPU
# node, with the same uv environment as the federated client.
#
# Fill in the four paths below, then:  bash run_anschutz_local_2_padova_inference.sh
#
# Send back only:  $OUT_DIR/anschutz_local_2_padova_results.txt
# Keep at UniPD:   $OUT_DIR/{resnet,retfound}/predictions.csv and
#                  patient_predictions.csv (per-image scores; inputs to delong_test.py)
set -euo pipefail
cd "$(dirname "$0")"

# ---- fill these in ------------------------------------------------------------
# UniPD ImageFolder root: must contain test/<class>/ (the same root the FL client uses)
DATA_PATH="/path/to/unipd/data"
# The two checkpoints from CU Anschutz, wherever you saved the download
RESNET_CKPT="/path/to/local_ucd_resnet/model_best_val_auc.pth"
RETFOUND_CKPT="/path/to/local_ucd_retfound/model_best_val_auc.pth"
# Where the results go
OUT_DIR="runs/anschutz_local_2_padova"
# -------------------------------------------------------------------------------

uv run --frozen python anschutz_local_2_padova_inference.py \
  --data-path "$DATA_PATH" \
  --resnet-checkpoint "$RESNET_CKPT" \
  --retfound-checkpoint "$RETFOUND_CKPT" \
  --out-dir "$OUT_DIR" \
  --gpu-index 0