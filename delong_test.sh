#!/usr/bin/env bash
# DeLong tests on one site's test set. Each path is an inference.py output folder.
set -euo pipefail
cd "$(dirname "$0")"

SITE="CU Anschutz"
FED_RETFOUND="/path/to/federated_retfound/inference_test"
FED_RESNET="/path/to/federated_resnet/inference_test"
UCD_RETFOUND="/data/russ/MS_NF_FL/runs/local/ucd/local_ucd_retfound/inference_test"
UCD_RESNET="/data/russ/MS_NF_FL/runs/local/ucd/local_ucd_resnet/inference_test"
UNIPD_RETFOUND="/path/to/unipd_local_retfound/inference_test"
UNIPD_RESNET="/path/to/unipd_local_resnet/inference_test"

uv run --frozen python delong_test.py --test-site "$SITE" \
  --compare "RETFound: federated vs CU Anschutz only" "$FED_RETFOUND" "$UCD_RETFOUND" \
  --compare "RETFound: federated vs UniPD only"       "$FED_RETFOUND" "$UNIPD_RETFOUND" \
  --compare "ResNet50: federated vs CU Anschutz only" "$FED_RESNET"   "$UCD_RESNET" \
  --compare "ResNet50: federated vs UniPD only"       "$FED_RESNET"   "$UNIPD_RESNET" \
  --out-dir runs/delong