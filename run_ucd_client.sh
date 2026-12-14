#!/usr/bin/env bash
# on ophlappc10 — UCD site (Flower SuperNode)
#
# Dials out to the SuperLink and runs the training the server sends. Start it
# before or after run_trial.sh; it waits for the run either way, and exits once
# the server finishes (0) or aborts (1) the run.
#
# Connection log: logs/connection_ucd_<stamp>.txt — every failed connection
# attempt with a diagnosis, a 30 s TCP/TLS probe of the server, memory/GPU,
# signals, and how the process ended (see README.md).
#
# --weights-path is optional and does NOT seed training: the client is
# overwritten with the server's global weights before its first gradient step.
# When given, the local checkpoint is fingerprinted and compared against the
# server's, which catches the two sites holding different RETFound files.
#
# The final global weights are written to runs/fl_clients/ucd/<trial>/ when the
# run finishes; pass --save-path to put them somewhere else.
set -euo pipefail
cd "$(dirname "$0")"

FL_TOKEN=158a6bef3ec90e23620d9d5bb3fd0a3f uv run --frozen python run_supernode.py \
  --site ucd \
  --data-path /data/giacomo/Hereditary_MS/data/MS_cohort_non_MS_ctrls \
  --cache-path /data/giacomo/Hereditary_MS/data/MS_cohort_non_MS_ctrls/cache/ucd_512 \
  --server 127.0.0.1:9092 \
  --ca-cert certs/ca.crt \
  --trial-tag 14122026_flwr_final_test_resnet \
  --weights-path /data/russ/weights/retfound_oct.safetensors \
  --gpu-index 0
