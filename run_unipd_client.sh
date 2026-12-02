#!/usr/bin/env bash
# on Mattia's SLURM node — UniPD site (Flower SuperNode)
#
# One-time setup on the UniPD machine (no pyenv / pip needed):
#   curl -LsSf https://astral.sh/uv/install.sh | sh
#   cd <this repo> && uv sync --frozen      # exact versions from uv.lock
#
# Dials out to 140.226.4.75:9092 (nothing inbound is needed here) and runs the
# training the server sends. Exits once the server finishes (0) or aborts (1)
# the run.
#
# Connection log: logs/connection_unipd_<stamp>.txt. If the connection drops,
# send this file to UCD — it records every failed attempt with a diagnosis
# (REFUSED / TIMEOUT = firewall DROP / UNREACHABLE = firewall REJECT / RESET /
# TLS), a 30 s TCP/TLS probe of the server, memory and SLURM time left every
# minute, every signal (SIGTERM = scancel/walltime, SIGHUP = closed terminal),
# and whether the previous run was SIGKILLed (OOM / SLURM hard kill).
#
# --weights-path points at UniPD's own copy of the RETFound checkpoint; it does
# not have to sit where the server's does. It is optional and does NOT seed
# training — the client is overwritten with the server's global weights before
# its first gradient step. When given, the local checkpoint is fingerprinted and
# compared against the server's, which catches the two sites holding different
# RETFound files.
#
# Request at least 24 GB of host RAM for a retfound run: each weight exchange
# transiently holds several copies of the 1.2 GB model outside the GPU.
#
# --save-path is where this site keeps its own copy of the final global weights
# when the run finishes. Point it somewhere with room — a retfound checkpoint is
# ~1.2 GB, and the default lands in runs/fl_clients/unipd/<trial>/ relative to
# wherever the job was launched.
#
# --ca-cert is the ca.crt from UCD (the same file as for MS_FL_DEBUG); it is how
# this client knows it is talking to the real server over TLS.
set -euo pipefail
cd "$(dirname "$0")"

FL_TOKEN=b07ccfadd516825c604811dc161d4b73 uv run --frozen python run_supernode.py \
  --site unipd \
  --data-path /data/giacomo/Hereditary_MS/data/MS_cohort_non_MS_ctrls \
  --cache-path /data/giacomo/Hereditary_MS/noflower_FL/test_files/unipd_fake_cache \
  --server 140.226.4.75:9092 \
  --ca-cert certs/ca.crt \
  --trial-tag nonretina_matched_10122026 \
  --weights-path /path/on/unipd/retfound_oct.safetensors \
  --save-path /path/on/unipd/20260918_retfound_final.pth \
  --gpu-index 0
