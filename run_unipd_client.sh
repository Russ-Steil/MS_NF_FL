#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

FL_TOKEN=b07ccfadd516825c604811dc161d4b73 .venv/bin/python run_supernode.py \
  --site unipd \
  --data-path /home/bovo/dataset_diviso \
  --cache-path /home/bovo/unipd_512_cache \
  --server 140.226.4.75:9092 \
  --ca-cert certs/ca.crt \
  --trial-tag 14122026_flwr_final_test_resnet \
  --weights-path /home/bovo/RETFound/RETFound_mae_natureOCT.pth \
  --save-path /home/bovo/MS_NF_FL/nonretina_matched_10122026_final.pth \
  --gpu-index 0