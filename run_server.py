#!/usr/bin/env python3
"""
Start the Flower SuperLink (the federated server) with connection debugging.

This is `flower-superlink`, run in-process so that:
  * logs/connection_server_<stamp>.txt records Flower's DEBUG output, the
    ServerApp's console, every site's Fleet traffic (failed requests, sites
    hanging up mid-request, sites going silent and coming back), uvicorn errors,
    signals and memory — see fl_debug.py
  * only the Fleet API is reachable from other machines. Flower 1.45 serves its
    Control API (which submits runs, i.e. executes code here) on the same port;
    it is refused to every non-loopback address.

TLS is mandatory and uses the same certificates as before (certs/server.crt
must cover IP:140.226.4.75 and IP:127.0.0.1).

Nothing trains until a run is submitted — run_trial.sh starts this, waits for
it, and submits the run with `flwr run`.
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description="Flower SuperLink for the MS classifier")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=9092)
    ap.add_argument("--tls-cert", default=str(HERE / "certs" / "server.crt"))
    ap.add_argument("--tls-key", default=str(HERE / "certs" / "server.key"))
    ap.add_argument("--ca-cert", default=str(HERE / "certs" / "ca.crt"))
    ap.add_argument("--log-dir", default=str(HERE / "logs"))
    args = ap.parse_args()

    for label, p in (("--tls-cert", args.tls_cert), ("--tls-key", args.tls_key),
                     ("--ca-cert", args.ca_cert)):
        if not Path(p).is_file():
            raise SystemExit(f"{label} does not exist: {p} — see 'TLS certificates' "
                             f"in README.md")

    # Flower starts flower-superexec / flwr-serverapp / flwr-clientapp by name;
    # make sure this venv's copies are the ones found
    os.environ["PATH"] = (os.path.dirname(sys.executable) + os.pathsep
                          + os.environ.get("PATH", ""))

    import fl_debug
    fl_debug.start_session("server", args.log_dir, extra={
        "listen": f"{args.host}:{args.port}", "tls_cert": args.tls_cert,
    })
    watch = fl_debug.PeerWatch()
    watch.start()
    # per-site chunk byte counts; the ServerApp (a child process, inherits the
    # environment) reads them to print download/upload progress for each site
    stats = Path(args.log_dir).resolve() / ".transfer_stats.json"
    os.environ["FL_TRANSFER_STATS"] = str(stats)
    counter = fl_debug.TransferCounter(stats)
    counter.start()

    import importlib
    superlink_main = importlib.import_module("flwr.superlink.main")
    # the package re-exports the function under the module's own name
    superlink_cli = importlib.import_module("flwr.superlink.cli.flower_superlink")

    create_app = superlink_main.create_app

    def create_app_guarded(*a, **kw):
        fastapi_app = create_app(*a, **kw)
        fastapi_app.add_middleware(fl_debug.FleetGuardMiddleware, watch=watch,
                                   counter=counter)
        return fastapi_app

    superlink_main.create_app = create_app_guarded

    uvicorn_cfg = superlink_cli.get_uvicorn_log_config
    superlink_cli.get_uvicorn_log_config = (
        lambda level: fl_debug.uvicorn_log_config_with_file(uvicorn_cfg(level)))

    sys.argv = [
        "flower-superlink",
        "--host", args.host, "--port", str(args.port),
        "--ssl-certfile", args.tls_cert,
        "--ssl-keyfile", args.tls_key,
        "--ssl-ca-certfile", args.ca_cert,
        # the ServerApp runs in this venv (uv sync --frozen); never let Flower
        # build a second environment per run
        "--disable-runtime-dependency-installation",
    ]
    superlink_cli.flower_superlink()


if __name__ == "__main__":
    main()
