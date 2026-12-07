#!/usr/bin/env python3
"""
Start this site's Flower SuperNode (the federated client) with connection
debugging.

This is `flower-supernode`, run in-process. It dials out to the SuperLink —
nothing inbound is needed here, so it runs unchanged on a SLURM compute node —
and runs fl_client.py's ClientApp for every message the server sends.

Everything about the connection goes to logs/connection_<site>_<stamp>.txt
(see fl_debug.py): Flower's retried HTTP failures with a diagnosis, an
independent TCP/TLS/HTTP probe of the SuperLink every 30 s that classifies any
outage (refused / silently dropped / ICMP-rejected / reset / TLS), memory, GPU
and SLURM time left every minute, every signal, and how the process ended.

The flags are the old fl_client.py ones; they are handed to the ClientApp as
the SuperNode's --node-config. The SuperNode exits once the server says the run
is finished (0) or aborted (1).
"""
import argparse
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITES = ("ucd", "unipd")
EXIT_GRACE_S = 20.0


def parse_server(value):
    """'https://140.226.4.75:9092' or '140.226.4.75:9092' -> (host, port)."""
    v = value.strip()
    for prefix in ("https://", "http://"):
        if v.startswith(prefix):
            v = v[len(prefix):]
    v = v.rstrip("/")
    host, _, port = v.rpartition(":")
    if not host or not port.isdigit():
        raise SystemExit(f"--server must look like 140.226.4.75:9092, got {value!r}")
    return host.strip("[]"), int(port)


def toml_str(s):
    return json.dumps(str(s))


def main():
    ap = argparse.ArgumentParser(description="Flower SuperNode for the MS classifier")
    ap.add_argument("--site", required=True, choices=SITES,
                    help="site id, must match a sites.<id> entry on the server")
    ap.add_argument("--data-path", required=True,
                    help="directory holding train/ and val/")
    ap.add_argument("--server", required=True,
                    help="SuperLink address, e.g. 140.226.4.75:9092")
    ap.add_argument("--token", default=os.environ.get("FL_TOKEN", ""),
                    help="site token; defaults to $FL_TOKEN")
    ap.add_argument("--ca-cert", default=str(HERE / "certs" / "ca.crt"),
                    help="CA certificate the server's TLS certificate is checked "
                         "against (default: certs/ca.crt in this repo)")
    ap.add_argument("--cache-path", default=None,
                    help="directory of .pt tensors from cache_images.py; "
                         "falls back to decoding from --data-path when omitted")
    ap.add_argument("--trial-tag", default="unknown")
    ap.add_argument("--weights-path", default=None,
                    help="this site's RETFound checkpoint. Optional: the server's "
                         "copy is what seeds the federation, so this is used to "
                         "verify the two sites hold the same checkpoint")
    ap.add_argument("--save-path", default=None,
                    help="where to write this site's copy of the final global "
                         "weights (default: runs/fl_clients/<site>/<trial>/"
                         "model_federated_final.pth)")
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--log-dir", default="logs",
                    help="where the connection_<site>_*.txt logs go")
    ap.add_argument("--runtime-port", type=int, default=9094,
                    help="local port for the SuperNode <-> ClientApp API "
                         "(127.0.0.1 only)")
    args = ap.parse_args()

    if not args.token:
        print("no token supplied; pass --token or set FL_TOKEN", file=sys.stderr)
        sys.exit(2)
    if not os.path.isfile(args.ca_cert):
        print(f"CA certificate not found: {args.ca_cert} — get ca.crt from the "
              f"server operator (see 'TLS certificates' in README.md)",
              file=sys.stderr)
        sys.exit(2)
    host, port = parse_server(args.server)

    log_dir = Path(args.log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    finish_file = log_dir / f".{args.site}_run_finished_{os.getpid()}.json"
    finish_file.unlink(missing_ok=True)

    # Flower starts flower-superexec / flwr-serverapp / flwr-clientapp by name;
    # make sure this venv's copies are the ones found
    os.environ["PATH"] = (os.path.dirname(sys.executable) + os.pathsep
                          + os.environ.get("PATH", ""))

    import fl_debug
    fl_debug.start_session(args.site, log_dir, extra={
        "superlink": f"{host}:{port}", "ca_cert": os.path.abspath(args.ca_cert),
        "trial_tag": args.trial_tag, "gpu_index": args.gpu_index,
    })
    fl_debug.NetworkProbe(host, port, args.ca_cert).start()
    # % progress of every weight download/upload; the ClientApp (a child
    # process) writes the model size here at join so the first download has a total
    hint = log_dir / f".{args.site}_weights_bytes_{os.getpid()}"
    hint.unlink(missing_ok=True)
    os.environ["FL_TRANSFER_HINT"] = str(hint)
    fl_debug.install_transfer_progress()

    node_config = {
        "site": toml_str(args.site),
        "token": toml_str(args.token),
        "data-path": toml_str(os.path.abspath(args.data_path)),
        "cache-path": toml_str(os.path.abspath(args.cache_path) if args.cache_path else ""),
        "weights-path": toml_str(os.path.abspath(args.weights_path) if args.weights_path else ""),
        "save-path": toml_str(os.path.abspath(args.save_path) if args.save_path else ""),
        "trial-tag": toml_str(args.trial_tag),
        "gpu-index": str(int(args.gpu_index)),
        "out-root": toml_str(os.path.abspath(os.path.join("runs", "fl_clients"))),
        "finish-file": toml_str(finish_file),
    }

    exit_code = {"value": None}

    def watch_finish():
        """The ClientApp drops finish_file when the server ends the run; give it
        time to deliver its reply, then shut the SuperNode down."""
        while not finish_file.exists():
            time.sleep(2)
        try:
            info = json.loads(finish_file.read_text())
        except Exception:
            info = {"status": "done"}
        status = info.get("status", "done")
        exit_code["value"] = 0 if status == "done" else 1
        fl_debug.log("EVENT", f"server ended the run: {status}"
                     + (f" — {info.get('reason')}" if info.get("reason") else "")
                     + f"; stopping the SuperNode in {EXIT_GRACE_S:.0f}s")
        time.sleep(EXIT_GRACE_S)
        finish_file.unlink(missing_ok=True)
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(30)
        os._exit(exit_code["value"])

    threading.Thread(target=watch_finish, name="fl-finish", daemon=True).start()

    sys.argv = [
        "flower-supernode",
        "--superlink", f"{host}:{port}",
        "--root-certificates", os.path.abspath(args.ca_cert),
        "--port", str(args.runtime_port),
        "--node-config", " ".join(f"{k}={v}" for k, v in node_config.items()),
    ]
    from flwr.supernode.cli import flower_supernode
    try:
        flower_supernode()
    except SystemExit as e:
        if exit_code["value"] is not None:
            code = exit_code["value"]
        else:
            # Flower stopped on its own, without the server ending the run
            code = e.code if e.code not in (0, None) else 1
            fl_debug.log("EXIT", "the SuperNode stopped WITHOUT the server ending "
                                 "the run — the reason is in the DIAGNOSIS / CRASH "
                                 "/ SIGNAL lines just above")
        hint.unlink(missing_ok=True)
        fl_debug.log("EXIT", f"SuperNode stopped (exit code {code})")
        raise SystemExit(code)


if __name__ == "__main__":
    main()
