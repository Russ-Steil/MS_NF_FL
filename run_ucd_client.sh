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
  --data-path /data/russ/MS_NF_FL/symlinks/nonretina_ms_matched \
  --cache-path /data/russ/MS_NF_FL/ucd_512_nonretina_matched_cache \
  --server 127.0.0.1:9092 \
  --ca-cert certs/ca.crt \
  --trial-tag nonretina_matched_10122026 \
  --weights-path /data/russ/weights/retfound_oct.safetensors \
  --gpu-index 0
