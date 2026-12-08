#!/usr/bin/env bash
# Launches the federated server: starts the Flower SuperLink (run_server.py),
# submits the run, streams its log, and stops the SuperLink when the run ends.
# The run waits for both sites, does the 5-trip debug round, then trains.
#
# The backbone is set here and only here: the server sends it to every site with
# each message, so the sites do not need matching command lines.
#
# resnet (the original model, SGD) — use as the --run-config below:
#   'backbone="resnet" batch-size=4 lr=0.0001 trial-tag="20260917_test"'
#
# retfound (ViT-L, AdamW + layer decay). retfound-weights is required — the
# server's checkpoint is what seeds every site. Add retfound-finetune=false to
# freeze the encoder and train only fc_norm and the head.
#
# String values need double quotes inside the single-quoted --run-config
# (TOML syntax): trial-tag="x", backbone="retfound".
#
# Connection logs: logs/connection_server_<stamp>.txt (see README.md).
set -euo pipefail
cd "$(dirname "$0")"

PORT=9092
export FLWR_HOME="$PWD/.flwr"
mkdir -p "$FLWR_HOME" logs

# where `flwr run` finds the SuperLink (local; the Control API is loopback-only)
cat > "$FLWR_HOME/config.toml" <<EOF
[superlink]
default = "ms-fl"

[superlink.ms-fl]
address = "127.0.0.1:${PORT}"
root-certificates = "$PWD/certs/ca.crt"
EOF

uv run --frozen python run_server.py --port "$PORT" > logs/superlink_console.txt 2>&1 &
SUPERLINK_PID=$!
trap 'kill -TERM $SUPERLINK_PID 2>/dev/null; wait $SUPERLINK_PID 2>/dev/null || true' EXIT

echo "starting SuperLink on :${PORT} (pid $SUPERLINK_PID) ..."
until grep -q "Application startup complete" logs/superlink_console.txt 2>/dev/null; do
  if ! kill -0 "$SUPERLINK_PID" 2>/dev/null; then
    echo "SuperLink failed to start:"; tail -n 30 logs/superlink_console.txt; exit 1
  fi
  sleep 1
done
echo "SuperLink up — start the sites (run_ucd_client.sh / run_unipd_client.sh) if they are not running yet"

uv run --frozen flwr run . ms-fl --stream --run-config 'backbone="retfound"
  retfound-weights="/data/russ/weights/retfound_oct.safetensors"
  retfound-lr=0.001
  batch-size=1
  local-epochs=10
  save-round-weights=true
  save-round-weights-every=20
  debug-round-trips=0
  flip-test=true
  trial-tag="12082026_flipped_test"'
