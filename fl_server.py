#!/usr/bin/env python3
"""
Flower ServerApp for the MS classifier.

Launched by `flwr run` (see run_trial.sh) on the SuperLink started by
run_server.py. The backbone (resnet or retfound) comes from the run-config and
is sent to every site in each message along with the reference state_dict
layout, so all three processes build the same model.

Flow (unchanged from the pre-Flower version):
    1. wait until min-nodes sites have joined: each new SuperNode gets a
       query.join, builds the model, checks its layout against ours, and
       replies with its token and class counts
    2. set the common per-class train cap and val size from those counts
    3. DEBUG ROUND: the global (RETFound) weights make debug-round-trips full
       round trips to every site, SHA-256 verified both ways and timed
    4. num-server-rounds x (train -> FedAvg -> evaluate), with the same
       TensorBoard / CSV / checkpoint outputs as before

Design note: the server never receives per-sample labels or probabilities.
Each client reports only scalar summaries of its own data (loss, accuracy,
AUC, n). The server aggregates those into weighted global scalars and keeps
them broken out per site. All AUCs are computed locally by each client on its
own validation set — there is no pooled/global ROC.

Failure policy: the first client error, any round that returns fewer results
than min-nodes, a round timeout, and any site that stays offline (no SuperNode
heartbeat reaching the SuperLink) for longer than heartbeat-timeout-s aborts the
whole run. Every offline/online transition is logged the moment it is seen.
The reason names the site and is written to failure.log and final_metrics.json.
"""
import csv
import json
import logging
import os
import platform
import sys
import threading
import time
import traceback
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
from torch.utils.tensorboard import SummaryWriter

import tomllib

from flwr.app import ConfigRecord, Context, Message, RecordDict
from flwr.serverapp import Grid, ServerApp

from fl_common import (
    BOLD, CYAN, DIM, GREEN, RED, RESET, YELLOW, digest, fedavg, from_record,
    manifest_of, nbytes, now_hms, now_iso, paint, to_record,
)
from fl_client import xor_params
from model import (BACKBONES, RETFOUND_INPUT_HW, build_model,
                   encoder_fingerprint)
from train import plot_auc_curves, plot_loss_curves

# ---- config ----
RESULTS_ROOT = Path("/data/russ/MS_NF_FL/results")
TB_ROOT = Path("/data/russ/MS_NF_FL/runs/fl_server")
POS_LABEL_NAME = "MS"
NEG_LABEL_NAME = "CTRL"
DEFAULT_ROUND_TIMEOUT_S = 7200.0
DEFAULT_HEARTBEAT_TIMEOUT_S = 300.0
POLL_S = 1.0
WAITING_NOTE_EVERY_S = 600.0
FINISH_WAIT_S = 60.0
# ----------------

_LOGGER = logging.getLogger("ms_server")

app = ServerApp()


class RunAborted(RuntimeError):
    """Raised to terminate the run after a client-side or connectivity failure."""


def log(msg: str) -> None:
    _LOGGER.info(f"[server] {msg}")


def event(msg: str, color: str) -> None:
    """Colored to the terminal, plain to log.log."""
    print(paint(msg, color), flush=True)
    _LOGGER.info(msg)


def setup_logging(output_dir: Path) -> None:
    path = Path(output_dir) / "log.log"

    _LOGGER.setLevel(logging.INFO)
    _LOGGER.handlers.clear()
    _LOGGER.propagate = False

    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    fh = logging.FileHandler(path, mode="a")
    fh.setFormatter(fmt)
    _LOGGER.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    _LOGGER.addHandler(sh)


def weighted_scalar(pairs, key):
    """pairs is [(num_examples, metrics_dict), ...]."""
    num = sum(n * float(m[key]) for n, m in pairs if key in m and m[key] == m[key])
    den = sum(n for n, m in pairs if key in m and m[key] == m[key])
    return num / den if den else float("nan")


def fmt(x, nd=4):
    return f"{x:.{nd}f}" if x == x else "nan"


class SiteNames:
    """Display names for the configured sites."""

    def __init__(self, sites_cfg):
        self.display = {sid: str(e["display-name"]) for sid, e in sites_cfg.items()}

    def name(self, site_id):
        return self.display.get(site_id, site_id)


def train_cap_from_counts(site_counts, participants, registry):
    """
    The per-class train draw every site shares: the smallest minority-class
    count across participants. The site that sets it trains on everything it
    would have anyway; larger sites downsample to match, redrawing each epoch.

    Returns (cap, {site: its own minority count}), or (None, reason) if some
    participant never reported.
    """
    per_site = {}
    for sid in sorted(participants):
        counts = site_counts.get(sid)
        if not counts:
            return None, f"{registry.name(sid)} reported no train class counts"
        per_site[sid] = min(counts.values())
    if not per_site:
        return None, "no participants reported train class counts"
    return min(per_site.values()), per_site


def val_cap_from_counts(site_val_counts, participants, registry):
    """
    The val size every site shares: the smallest whole val split across
    participants. The site that sets it validates on everything; larger sites
    validate on a fixed, class-stratified subset of that size (drawn once
    client-side, identical every round), so the size-weighted global val
    metrics weight the sites equally.

    Returns (cap, {site: its own val size}), or (None, reason) if some
    participant never reported.
    """
    per_site = {}
    for sid in sorted(participants):
        counts = site_val_counts.get(sid)
        if not counts:
            return None, f"{registry.name(sid)} reported no val class counts"
        per_site[sid] = sum(counts.values())
    if not per_site:
        return None, "no participants reported val class counts"
    return min(per_site.values()), per_site


# ---------------------------------------------------------------- config

def as_bool(value, key):
    """Coerce a run-config value to bool (overrides may arrive as strings)."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "on"):
        return True
    if text in ("false", "0", "no", "off"):
        return False
    raise SystemExit(
        f"run-config '{key}' must be a boolean (true/false), got {value!r}"
    )


def split_run_config(run_config):
    """
    Flower hands the [tool.flwr.app.config] table over flattened, so the site
    table arrives as 'sites.ucd.display-name' etc. Returns (rc, sites_cfg).
    """
    rc, sites = {}, {}
    for k, v in dict(run_config).items():
        if k.startswith("sites."):
            _, sid, field = k.split(".", 2)
            sites.setdefault(sid, {})[field] = v
        elif k == "sites" and isinstance(v, dict):
            for sid, entry in v.items():
                sites.setdefault(sid, {}).update(entry)
        else:
            rc[k] = v
    if not sites:
        raise SystemExit("run-config has no sites.<id>.display-name / token entries")
    for sid, entry in sites.items():
        for field in ("display-name", "token"):
            if field not in entry:
                raise SystemExit(f"run-config sites.{sid} is missing '{field}'")
    return rc, sites


def pyproject_defaults():
    """The [tool.flwr.app.config] defaults bundled with this app, used to tell
    what the caller overrode on the command line."""
    path = Path(__file__).resolve().parent / "pyproject.toml"
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)["tool"]["flwr"]["app"]["config"]
    except Exception:
        return {}


# ---------------------------------------------------------------- aggregator

class Aggregator:
    """FedAvg plus timestamps, per-site metric tracking, TensorBoard, checkpointing."""

    def __init__(self, output_dir, tb_dir, run_config, expected_nodes, registry,
                 save_round_weights=False, save_every=1, num_rounds=None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # every client update plus the aggregate, every save_every rounds and
        # on the last round
        self.save_every = max(1, int(save_every))
        self.num_rounds = num_rounds
        self.round_weights_dir = None
        if save_round_weights:
            self.round_weights_dir = self.output_dir / "round_weights"
            self.round_weights_dir.mkdir(parents=True, exist_ok=True)

        self.tb_dir = Path(tb_dir)
        self.tb_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.tb_dir))

        self.global_csv = self.output_dir / "metrics_global.csv"
        self.site_csv = self.output_dir / "metrics_per_site.csv"
        self.failure_log = self.output_dir / "failure.log"

        self.registry = registry
        self.expected_nodes = int(expected_nodes)
        self.best_val_auc = -1.0
        self.best_round = -1
        self.t_start = time.time()
        self.round_t0 = {}
        self.fit_t0 = {}

        self.history = {
            "round": [], "timestamp": [], "elapsed_s": [], "round_duration_s": [],
            "train_loss": [], "train_auc": [], "train_acc": [],
            "val_loss": [], "val_auc": [], "val_acc": [],
        }
        self.per_site_history = {}
        self.pending_train = {"global": {}, "sites": {}, "duration_s": float("nan")}
        self._last_state_dict = None

        self._init_csvs()
        self._log_hparams(run_config)

    # ---------- setup ----------

    def _init_csvs(self):
        with open(self.global_csv, "w", newline="") as f:
            csv.writer(f).writerow([
                "round", "timestamp", "elapsed_s", "round_duration_s",
                "train_loss", "val_loss", "train_auc", "val_auc",
                "train_acc", "val_acc",
            ])
        with open(self.site_csv, "w", newline="") as f:
            csv.writer(f).writerow([
                "round", "timestamp", "elapsed_s", "site", "split",
                "n", "loss", "accuracy", "auc",
            ])

    def _log_hparams(self, rc):
        text = "\n".join(f"- **{k}**: {v}" for k, v in rc.items())
        self.writer.add_text("run/config", text, 0)
        self.writer.add_text("run/started_at", now_iso(), 0)

    def _append_global_csv(self, row):
        with open(self.global_csv, "a", newline="") as f:
            csv.writer(f).writerow(row)

    def _append_site_csv(self, rows):
        with open(self.site_csv, "a", newline="") as f:
            csv.writer(f).writerows(rows)

    def _site_slot(self, site):
        if site not in self.per_site_history:
            self.per_site_history[site] = {
                "train": {"round": [], "n": [], "loss": [], "acc": [], "auc": []},
                "val": {"round": [], "n": [], "loss": [], "acc": [], "auc": []},
            }
        return self.per_site_history[site]

    # ---------- failure handling ----------

    def abort(self, server_round, phase, reasons):
        ts = now_iso()
        elapsed = time.time() - self.t_start
        body = "\n".join(f"  [{i}] {r}" for i, r in enumerate(reasons))
        header = (f"RUN ABORTED at {ts} — round {server_round} {phase} "
                  f"(elapsed {elapsed/60:.1f} min)")
        detail = f"{header}\n{body}\n"

        event(f"round {server_round} {phase} FAILED — aborting run", RED)
        for r in reasons:
            print(paint(f"    reason: {r}", RED), flush=True)
            _LOGGER.info(f"    reason: {r}")

        with open(self.failure_log, "w") as f:
            f.write(detail)

        self.writer.add_text("run/failure", detail.replace("\n", "  \n"), server_round)
        self.writer.flush()

        self.write_outputs(server_round, status="failed",
                           failed_round=server_round, failed_phase=phase,
                           failure_reasons=reasons)
        self.writer.close()
        raise RunAborted(f"{header}\n{body}")

    # ---------- fit ----------

    def start_round(self, server_round):
        self.round_t0[server_round] = time.time()
        self.fit_t0[server_round] = time.time()
        log(f"round {server_round} — starting fit")

    def start_evaluate(self, server_round):
        log(f"round {server_round} — starting evaluate")

    def aggregate_fit(self, server_round, results, reference):
        """results: [(site_id, n, params, metrics), ...]. Returns new global params."""
        agg = fedavg(results, reference)
        fit_duration = time.time() - self.fit_t0.get(server_round, time.time())

        pairs, site_rows = [], {}
        for site, n, _params, m in results:
            pairs.append((n, m))
            site_rows[site] = {
                "n": n,
                "loss": float(m.get("loss", float("nan"))),
                "acc": float(m.get("accuracy", float("nan"))),
                "auc": float(m.get("auc", float("nan"))),
            }

        g = {
            "loss": weighted_scalar(pairs, "loss"),
            "acc": weighted_scalar(pairs, "accuracy"),
            "auc": weighted_scalar(pairs, "auc"),
        }
        self.pending_train = {"global": g, "sites": site_rows, "duration_s": fit_duration}

        log(f"round {server_round} TRAIN  loss={fmt(g['loss'])} acc={fmt(g['acc'])} "
            f"auc={fmt(g['auc'])}  ({fit_duration:.1f}s)")
        for site, r in site_rows.items():
            log(f"    [{site:<8}] n={r['n']:<6} loss={fmt(r['loss'])} "
                f"acc={fmt(r['acc'])} auc={fmt(r['auc'])}")

        # Save the aggregate directly. Building a throwaway model just to round
        # trip through load_state_dict validated nothing that deserialize_params
        # had not already checked against run.manifest, and at ViT-L size it cost
        # a 1.2 GB allocation every round.
        state_dict = OrderedDict(
            (k, torch.as_tensor(np.array(v))) for k, v in agg.items()
        )
        torch.save(state_dict, self.output_dir / "model_federated_final.pth")
        # the global model this round's clients started from
        prev_state_dict = self._last_state_dict
        self._last_state_dict = state_dict

        if self.round_weights_dir is not None and self._is_save_round(server_round):
            self._save_round_weights(server_round, results, state_dict,
                                     prev_state_dict)

        return agg

    def _is_save_round(self, server_round):
        return (server_round % self.save_every == 0
                or server_round == self.num_rounds)

    def _save_round_weights(self, server_round, results, server_state_dict,
                            prev_state_dict=None):
        """
        Client weights are each site's upload after local training in this
        round (started from the previous round's global); server weights are
        the FedAvg of those uploads. Same state_dict layout as the .pth
        checkpoints, so any of them loads with build_model() + load_state_dict.

        When saving only every save_every rounds, the previous round's global
        is written too: a client update is only placeable relative to the model
        it started from, so visualize_trajectory.py needs round r-1 to draw the
        round-r pulls and alignment.
        """
        d = self.round_weights_dir
        prev = server_round - 1
        if (prev_state_dict is not None and prev > 0
                and not self._is_save_round(prev)):
            torch.save(prev_state_dict, d / f"round_{prev:03d}_server.pth")
        for site, _n, params, _m in results:
            sd = OrderedDict((k, torch.as_tensor(np.array(v))) for k, v in params.items())
            torch.save(sd, d / f"round_{server_round:03d}_client_{site}.pth")
        torch.save(server_state_dict, d / f"round_{server_round:03d}_server.pth")
        log(f"round {server_round} — saved {len(results)} client + server "
            f"weights to {d}")

    def save_initial_weights(self, reference):
        """
        The global model every site starts round 1 from. Without it the round 1
        client updates have no origin, and the trajectory has no starting point.
        """
        if self.round_weights_dir is None:
            return
        sd = OrderedDict((k, torch.as_tensor(np.array(v))) for k, v in reference.items())
        path = self.round_weights_dir / "round_000_server.pth"
        torch.save(sd, path)
        log(f"saved initial global weights to {path}")

    # ---------- evaluate ----------

    def aggregate_evaluate(self, server_round, results):
        """results: [(site_id, loss, n, metrics), ...]."""
        ts = now_iso()
        elapsed = time.time() - self.t_start
        round_duration = time.time() - self.round_t0.get(server_round, time.time())

        pairs, val_sites = [], {}
        loss_num, loss_den = 0.0, 0
        for site, loss, n, m in results:
            pairs.append((n, m))
            loss_num += n * float(loss)
            loss_den += n
            val_sites[site] = {
                "n": n,
                "loss": float(m.get("loss", loss)),
                "acc": float(m.get("accuracy", float("nan"))),
                "auc": float(m.get("auc", float("nan"))),
            }

        if loss_den == 0:
            self.abort(server_round, "evaluate",
                       ["evaluate results carried no examples"])

        val_loss = loss_num / loss_den
        val_acc = weighted_scalar(pairs, "accuracy")
        val_auc = weighted_scalar(pairs, "auc")

        train_sites = self.pending_train.get("sites", {})
        gt = self.pending_train.get("global", {})

        h = self.history
        h["round"].append(server_round)
        h["timestamp"].append(ts)
        h["elapsed_s"].append(round(elapsed, 2))
        h["round_duration_s"].append(round(round_duration, 2))
        h["val_loss"].append(val_loss)
        h["val_auc"].append(val_auc)
        h["val_acc"].append(val_acc)
        h["train_loss"].append(gt.get("loss", float("nan")))
        h["train_auc"].append(gt.get("auc", float("nan")))
        h["train_acc"].append(gt.get("acc", float("nan")))

        for split, rows in (("train", train_sites), ("val", val_sites)):
            for site, r in rows.items():
                slot = self._site_slot(site)[split]
                slot["round"].append(server_round)
                slot["n"].append(r["n"])
                slot["loss"].append(r["loss"])
                slot["acc"].append(r["acc"])
                slot["auc"].append(r["auc"])

        self._append_global_csv([
            server_round, ts, f"{elapsed:.2f}", f"{round_duration:.2f}",
            f"{h['train_loss'][-1]:.6f}", f"{h['val_loss'][-1]:.6f}",
            f"{h['train_auc'][-1]:.6f}", f"{h['val_auc'][-1]:.6f}",
            f"{h['train_acc'][-1]:.6f}", f"{h['val_acc'][-1]:.6f}",
        ])
        site_rows_csv = []
        for split, rows in (("train", train_sites), ("val", val_sites)):
            for site, r in rows.items():
                site_rows_csv.append([
                    server_round, ts, f"{elapsed:.2f}", site, split,
                    r["n"], f"{r['loss']:.6f}", f"{r['acc']:.6f}", f"{r['auc']:.6f}",
                ])
        self._append_site_csv(site_rows_csv)

        self._write_tensorboard(server_round, gt, val_loss, val_acc, val_auc,
                                train_sites, val_sites, round_duration)

        log(f"round {server_round} VAL    loss={fmt(val_loss)} acc={fmt(val_acc)} "
            f"auc={fmt(val_auc)}  (round took {round_duration:.1f}s, "
            f"elapsed {elapsed/60:.1f} min)")
        for site, r in val_sites.items():
            log(f"    [{site:<8}] n={r['n']:<6} loss={fmt(r['loss'])} "
                f"acc={fmt(r['acc'])} auc={fmt(r['auc'])}")

        if val_auc == val_auc and val_auc > self.best_val_auc:
            self.best_val_auc = val_auc
            self.best_round = server_round
            if self._last_state_dict is not None:
                torch.save(self._last_state_dict,
                           self.output_dir / "model_best_val_auc.pth")
                log(f"new best val AUC {fmt(val_auc)} at round {server_round} "
                    f"— checkpoint saved")

        self.write_outputs(server_round)

    # ---------- outputs ----------

    def _write_tensorboard(self, rnd, gt, val_loss, val_acc, val_auc,
                           train_sites, val_sites, round_duration):
        w = self.writer

        w.add_scalar("Global/Train/Loss", gt.get("loss", float("nan")), rnd)
        w.add_scalar("Global/Train/Accuracy", gt.get("acc", float("nan")), rnd)
        w.add_scalar("Global/Train/AUC", gt.get("auc", float("nan")), rnd)
        w.add_scalar("Global/Val/Loss", val_loss, rnd)
        w.add_scalar("Global/Val/Accuracy", val_acc, rnd)
        w.add_scalar("Global/Val/AUC", val_auc, rnd)

        for site, r in train_sites.items():
            w.add_scalar(f"Site_{site}/Train/Loss", r["loss"], rnd)
            w.add_scalar(f"Site_{site}/Train/Accuracy", r["acc"], rnd)
            w.add_scalar(f"Site_{site}/Train/AUC", r["auc"], rnd)
        for site, r in val_sites.items():
            w.add_scalar(f"Site_{site}/Val/Loss", r["loss"], rnd)
            w.add_scalar(f"Site_{site}/Val/Accuracy", r["acc"], rnd)
            w.add_scalar(f"Site_{site}/Val/AUC", r["auc"], rnd)
            w.add_scalar(f"Site_{site}/Val/n", r["n"], rnd)

        def overlay(tag, rows, key, global_val):
            d = {s: r[key] for s, r in rows.items() if r[key] == r[key]}
            if global_val == global_val:
                d["global"] = global_val
            if d:
                w.add_scalars(tag, d, rnd)

        overlay("Compare/Train/Loss", train_sites, "loss", gt.get("loss", float("nan")))
        overlay("Compare/Train/Accuracy", train_sites, "acc", gt.get("acc", float("nan")))
        overlay("Compare/Train/AUC", train_sites, "auc", gt.get("auc", float("nan")))
        overlay("Compare/Val/Loss", val_sites, "loss", val_loss)
        overlay("Compare/Val/Accuracy", val_sites, "acc", val_acc)
        overlay("Compare/Val/AUC", val_sites, "auc", val_auc)

        w.add_scalar("Timing/round_duration_s", round_duration, rnd)
        w.add_scalar("Timing/fit_duration_s",
                     self.pending_train.get("duration_s", float("nan")), rnd)
        w.add_scalar("Timing/elapsed_min", (time.time() - self.t_start) / 60.0, rnd)
        w.flush()

    def write_outputs(self, server_round, status="running", failed_round=None,
                      failed_phase=None, failure_reasons=None):
        plot_loss_curves(self.history["train_loss"], self.history["val_loss"],
                         self.output_dir / "loss_curves.png")
        plot_auc_curves(self.history["train_auc"], self.history["val_auc"],
                        self.output_dir / "auc_curves.png")

        payload = {
            "status": status,
            "rounds_completed": server_round,
            "started_at": datetime.fromtimestamp(self.t_start).strftime("%Y-%m-%d %H:%M:%S"),
            "updated_at": now_iso(),
            "elapsed_s": round(time.time() - self.t_start, 2),
            "history": self.history,
            "per_site_history": self.per_site_history,
            "best_val_auc": self.best_val_auc if self.best_val_auc >= 0 else None,
            "best_round": self.best_round if self.best_round > 0 else None,
            "final_val_auc": self.history["val_auc"][-1] if self.history["val_auc"] else None,
            "final_val_loss": self.history["val_loss"][-1] if self.history["val_loss"] else None,
            "failed_round": failed_round,
            "failed_phase": failed_phase,
            "failure_reasons": failure_reasons,
        }
        with open(self.output_dir / "final_metrics.json", "w") as f:
            json.dump(payload, f, indent=2)


# ---------------------------------------------------------------- federation

TRANSFER_MIN_BYTES = 20 * 1024**2   # join / finish messages print no progress
TRANSFER_STEP_PCT = 10


def _bar(pct, width=20):
    n = max(0, min(width, int(round(pct / 100 * width))))
    return "[" + "#" * n + "." * (width - n) + "]"


def _dur(s):
    s = int(max(0, s))
    return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


def payload_bytes(content: RecordDict) -> int:
    return sum(len(a.data) for rec in content.array_records.values()
               for a in rec.values())


class TransferWatch:
    """
    Per-site download / upload progress of one exchange, from the chunk byte
    counts the SuperLink writes to $FL_TRANSFER_STATS (run_server.py). Logs a
    line at every 10 % each way; silent if the file is not there. Polls from
    its own thread: Grid.push_messages / pull_messages block the exchange loop
    for as long as the weights take to move.
    """

    def __init__(self, fed, rnd, phase, sites, contents, replied):
        self.fed, self.tag = fed, f"round {rnd} {phase}"
        self.replied = replied          # the exchange's replies dict (read only)
        self.lock = threading.Lock()
        self.stop_evt = threading.Event()
        self.path = os.environ.get("FL_TRANSFER_STATS")
        self.size = {s: payload_bytes(contents[s]) for s in sites}
        self.sites = [s for s in sites if self.size[s] >= TRANSFER_MIN_BYTES]
        if not self.path or not self.sites:
            self.sites = []
            return
        # baseline: a snapshot written after now, so the tail of the previous
        # exchange's upload is not counted as this one's
        t_start, snap = time.time(), {}
        for _ in range(20):
            snap = self._read()
            if snap.get("t", 0) >= t_start:
                break
            time.sleep(0.25)
        nodes = snap.get("nodes", {})
        self.base = {s: dict(nodes.get(str(fed.node_of[s]), {})) for s in self.sites}
        self.next = {s: {"down": TRANSFER_STEP_PCT, "up": TRANSFER_STEP_PCT}
                     for s in self.sites}
        now = time.time()
        # t_zero: last time a direction had moved nothing (≈ its start);
        # t_move: last time its byte count grew (≈ its end)
        self.t_zero = {s: {"down": now, "up": now} for s in self.sites}
        self.t_move = {s: {"down": now, "up": now} for s in self.sites}
        self.prev = {s: {"down": 0, "up": 0} for s in self.sites}
        self.closed = {s: set() for s in self.sites}

    def _read(self):
        try:
            with open(self.path) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def _line(self, site, way, sent, pct, final=False):
        total = self.size[site]
        verb = "download" if way == "down" else "upload"
        end = self.t_move[site][way] if final else time.time()
        el = max(end - self.t_zero[site][way], 1.0)
        rate = sent / el
        if final:
            tail = f"{sent / 1024**2:.0f} MB in {_dur(el)} ({rate / 1024**2:.1f} MB/s)"
        else:
            eta = (total - sent) / max(rate, 1)
            tail = (f"{sent / 1024**2:.0f}/{total / 1024**2:.0f} MB  "
                    f"{rate / 1024**2:.1f} MB/s  ETA {_dur(eta)}")
        log(f"{self.tag}: {self.fed.name(site)} {verb:<8} {_bar(pct)} {pct:3.0f}%  {tail}")

    def _close(self, site, way, sent):
        if way not in self.closed[site]:
            self.closed[site].add(way)
            if sent >= TRANSFER_MIN_BYTES:   # e.g. evaluate replies carry no weights
                self._line(site, way, sent, 100, final=True)

    def __enter__(self):
        if self.sites:
            threading.Thread(target=self._poll, name="transfer-progress",
                             daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.stop_evt.set()
        try:
            self.update()   # final lines for the replies that just arrived
        except Exception:
            pass

    def _poll(self):
        while not self.stop_evt.wait(1.0):
            try:
                self.update()
            except Exception:   # progress lines must never break the round
                pass

    def update(self):
        if not self.sites:
            return
        with self.lock:
            self._update(set(self.replied))

    def _update(self, replied):
        nodes = self._read().get("nodes", {})
        for s in self.sites:
            cur = nodes.get(str(self.fed.node_of[s]), {})
            b = self.base[s]
            moved = {w: cur.get(w, 0) - b.get(w, 0) for w in ("down", "up")}
            now = time.time()
            for w in ("down", "up"):
                if moved[w] <= 0:
                    self.t_zero[s][w] = now
                elif moved[w] > self.prev[s][w]:
                    self.t_move[s][w] = now
                self.prev[s][w] = moved[w]
            if (moved["down"] >= self.size[s] or moved["up"] > 0
                    or s in replied):              # site has all of the download
                self._close(s, "down", moved["down"])
            if s in replied or moved["up"] >= self.size[s]:
                self._close(s, "up", moved["up"])
            if s in replied:
                continue
            for w in ("down", "up"):
                if w in self.closed[s] or moved[w] <= 0:
                    continue
                pct = min(100.0 * moved[w] / self.size[s], 99.0)
                if pct >= self.next[s][w]:
                    while self.next[s][w] <= pct:
                        self.next[s][w] += TRANSFER_STEP_PCT
                    self._line(s, w, moved[w], pct)


class Federation:
    """
    Talks to the sites through the Flower Grid: join, debug round, rounds,
    finish. Every exchange is pushed to all participants at once and collected
    with per-site timing, error replies, liveness tracking and a timeout.
    """

    def __init__(self, grid, agg, names, tokens, min_nodes, round_timeout,
                 hb_timeout):
        self.grid = grid
        self.agg = agg
        self.names = names
        self.token_to_site = {str(t): s for s, t in tokens.items()}
        self.min_nodes = int(min_nodes)
        self.round_timeout = float(round_timeout)
        self.hb_timeout = float(hb_timeout)

        self.node_of = {}          # site -> node_id
        self.site_of = {}          # node_id -> site
        self.participants = set()  # sites in the run
        self.info = {}             # site -> join reply fields
        self.site_counts = {}
        self.site_val_counts = {}
        self.offline_since = {}    # site -> time it was first seen offline
        self.last_online = {}      # site -> last time it was seen online

    def name(self, site):
        return self.names.name(site)

    # ---- liveness ----

    def online_nodes(self):
        return set(int(n) for n in self.grid.get_node_ids())

    def check_liveness(self, rnd, phase, sites=None):
        """Log every offline/online transition; abort when a site stays offline
        past heartbeat-timeout-s."""
        sites = self.participants if sites is None else sites
        if not sites:
            return
        online = self.online_nodes()
        now = time.time()
        for site in sorted(sites):
            node = self.node_of[site]
            if node in online:
                self.last_online[site] = now
                if site in self.offline_since:
                    gap = now - self.offline_since.pop(site)
                    event(f"{self.name(site)} is back ONLINE at {now_hms()} after "
                          f"~{gap:.0f}s offline (round {rnd} {phase})", GREEN)
                continue
            if site not in self.offline_since:
                self.offline_since[site] = now
                seen = self.last_online.get(site)
                event(f"{self.name(site)} went OFFLINE at {now_hms()} during round "
                      f"{rnd} {phase}: its SuperNode heartbeats stopped reaching "
                      f"the SuperLink (last seen online "
                      f"{datetime.fromtimestamp(seen):%H:%M:%S} — see that site's "
                      f"logs/connection_{site}_*.txt for why). Waiting up to "
                      f"{self.hb_timeout:.0f}s for it to come back.", RED)
            elif now - self.offline_since[site] > self.hb_timeout:
                gone = now - self.offline_since[site]
                self.agg.abort(rnd, phase, [
                    f"{self.name(site)} dropped during round {rnd} {phase}: offline "
                    f"for {gone:.0f}s (timeout {self.hb_timeout:.0f}s), first seen "
                    f"offline at {datetime.fromtimestamp(self.offline_since[site]):%H:%M:%S}. "
                    f"The site's logs/connection_{site}_*.txt says why."
                ])

    # ---- message exchange ----

    def exchange(self, rnd, phase, message_type, contents, timeout=None):
        """
        contents: {site: RecordDict}. Pushes one message per site and waits for
        all replies. Returns ({site: reply}, {site: seconds from push to reply}).
        """
        timeout = self.round_timeout if timeout is None else float(timeout)
        sites = sorted(contents)
        msgs = [
            Message(contents[s], dst_node_id=self.node_of[s],
                    message_type=message_type, group_id=f"{phase} {rnd}", ttl=timeout)
            for s in sites
        ]
        replies, took = {}, {}
        with TransferWatch(self, rnd, phase, sites, contents, replies):
            return self._exchange(rnd, phase, sites, msgs, replies, took, timeout)

    def _exchange(self, rnd, phase, sites, msgs, replies, took, timeout):
        t0 = time.time()
        ids = list(self.grid.push_messages(msgs))
        site_of_msg = dict(zip(ids, sites))
        t_pushed = time.time()
        if t_pushed - t0 > 5:
            log(f"round {rnd} {phase}: handing the messages to the SuperLink took "
                f"{t_pushed - t0:.1f}s")

        deadline = t0 + timeout
        last_note = t0
        while len(replies) < len(ids):
            pending = [i for i in ids if site_of_msg[i] not in replies]
            for reply in self.grid.pull_messages(reply_to_message_ids=pending):
                site = site_of_msg.get(reply.metadata.reply_to_message_id)
                if site is None or site in replies:
                    continue
                took[site] = time.time() - t0
                if reply.has_error():
                    err = reply.error
                    why = err.reason
                    if int(err.code) == 5:  # NODE_UNAVAILABLE
                        why = ("node unavailable — its SuperNode lost contact with "
                               f"the SuperLink ({err.reason})")
                    self.agg.abort(rnd, phase, [
                        f"{self.name(site)} reported a failure in {phase} at round "
                        f"{rnd}: [flower error {err.code}] {why}"
                    ])
                replies[site] = reply
                log(f"round {rnd} {phase}: {self.name(site)} replied after "
                    f"{took[site]:.1f}s")
            if len(replies) == len(ids):
                break

            self.check_liveness(rnd, phase, sites=set(sites) - set(replies))
            now = time.time()
            if now > deadline:
                missing = [s for s in sites if s not in replies]
                self.agg.abort(rnd, phase, [
                    f"round timeout of {timeout:.0f}s expired waiting for "
                    f"{self.name(s)} in {phase}" for s in missing
                ])
            if now - last_note > WAITING_NOTE_EVERY_S:
                last_note = now
                waiting = ", ".join(self.name(s) for s in sites if s not in replies)
                log(f"round {rnd} {phase}: still waiting for {waiting} "
                    f"({(now - t0) / 60:.0f} min so far)")
            time.sleep(POLL_S)
        return replies, took

    # ---- join ----

    def wait_for_sites(self, spec_config):
        """Send query.join to every SuperNode that shows up until min-nodes
        sites have joined with a valid token."""
        log(f"waiting for {self.min_nodes} site(s) to connect...")
        asked = {}        # node_id -> message id
        ignored = set()   # nodes refused (bad token, duplicate)
        t_last_note = time.time()
        while len(self.participants) < self.min_nodes:
            online = self.online_nodes()
            fresh = [n for n in online
                     if n not in asked and n not in ignored and n not in self.site_of]
            for node in fresh:
                log(f"SuperNode {node} connected — sending join")
                msg = Message(RecordDict({"config": ConfigRecord(spec_config)}),
                              dst_node_id=node, message_type="query.join",
                              group_id="join", ttl=self.round_timeout)
                (mid,) = list(self.grid.push_messages([msg]))
                asked[node] = mid

            if asked:
                by_mid = {m: n for n, m in asked.items()}
                for reply in self.grid.pull_messages(reply_to_message_ids=list(by_mid)):
                    node = by_mid.get(reply.metadata.reply_to_message_id)
                    if node is None:
                        continue
                    del asked[node]
                    self._handle_join(node, reply, ignored)

            if time.time() - t_last_note > WAITING_NOTE_EVERY_S:
                t_last_note = time.time()
                have = ", ".join(self.name(s) for s in sorted(self.participants)) or "none"
                log(f"still waiting for sites to join (joined: {have}; "
                    f"SuperNodes online: {len(online)})")
            time.sleep(POLL_S)

        names = ", ".join(sorted(self.name(s) for s in self.participants))
        event(f"all {len(self.participants)} site(s) connected: {names} — "
              f"starting run", CYAN)

    def _handle_join(self, node, reply, ignored):
        if reply.has_error():
            err = reply.error
            # a client that cannot build a matching model is fatal, as before
            self.agg.abort(0, "join", [
                f"SuperNode {node} failed to join: [flower error {err.code}] "
                f"{err.reason}"
            ])
        c = reply.content["config"]
        site = self.token_to_site.get(str(c.get("token", "")))
        claimed = str(c.get("site", "?"))
        if site is None:
            log(f"SuperNode {node} (claims site '{claimed}', host {c.get('host')}) "
                f"presented an unknown token — ignored")
            ignored.add(node)
            return
        if site != claimed:
            log(f"SuperNode {node} has {site}'s token but says it is '{claimed}' "
                f"— ignored")
            ignored.add(node)
            return
        old = self.node_of.get(site)
        if old is not None and old != node:
            if old in self.online_nodes():
                log(f"{self.name(site)} joined twice (SuperNodes {old} and {node}) "
                    f"— keeping {old}, ignoring {node}")
                ignored.add(node)
                return
            log(f"{self.name(site)} re-joined as SuperNode {node} "
                f"(previous SuperNode {old} is offline)")
            self.site_of.pop(old, None)

        self.node_of[site] = node
        self.site_of[node] = site
        self.participants.add(site)
        self.last_online[site] = time.time()
        self.info[site] = {k: c.get(k) for k in
                           ("host", "python", "torch", "timm", "numpy", "flwr", "device")}
        counts = {int(k): int(v) for k, v in json.loads(c["train_class_counts"]).items()}
        val_counts = {int(k): int(v) for k, v in json.loads(c["val_class_counts"]).items()}
        self.site_counts[site] = counts
        self.site_val_counts[site] = val_counts
        event(f"{self.name(site)} is connected as of {now_hms()} "
              f"(SuperNode {node}, host {c.get('host')}, {c.get('device')})", GREEN)
        log(f"{self.name(site)} reports train class counts {counts}")
        log(f"{self.name(site)} reports val class counts {val_counts}")
        log(f"{self.name(site)} versions: python {c.get('python')} torch "
            f"{c.get('torch')} timm {c.get('timm')} numpy {c.get('numpy')} "
            f"flwr {c.get('flwr')}")
        ours = {"torch": torch.__version__, "numpy": np.__version__}
        try:
            import timm
            import flwr
            ours.update(timm=timm.__version__, flwr=flwr.__version__)
        except Exception:
            pass
        for k, v in ours.items():
            if c.get(k) and str(c.get(k)) != str(v):
                event(f"WARNING: {self.name(site)} runs {k} {c.get(k)}, the server "
                      f"runs {v} — run `uv sync --frozen` at that site", YELLOW)

    # ---- debug round ----

    def debug_round(self, reference, manifest, trips):
        """The global weights make `trips` full round trips to every site.

        Each direction is XOR-masked with its own byte so Flower's
        content-addressed object store can never answer from a cache — every
        trip really moves the full payload down and back up. Both ends check the
        SHA-256 of the unmasked weights.
        """
        if trips <= 0:
            log("debug round disabled (debug-round-trips = 0)")
            return
        want = digest(reference)
        mb = nbytes(reference) / 1024**2
        event(f"DEBUG ROUND: sending the global weights ({mb:.0f} MB, sha256 "
              f"{want[:16]}…) to every site and back, {trips} times", CYAN)
        per_site = {s: [] for s in self.participants}
        for trip in range(1, trips + 1):
            k_down, k_up = (2 * trip + 1) % 256, (2 * trip + 2) % 256
            record = to_record(xor_params(reference, k_down))
            cfg = ConfigRecord({"trip": trip, "trips": trips, "sha256": want,
                                "key-down": k_down, "key-up": k_up,
                                "server_round": 0})
            t_sent = time.time()
            replies, took = self.exchange(
                0, f"debug trip {trip}/{trips}", "query.echo",
                {s: RecordDict({"arrays": record, "config": cfg})
                 for s in self.participants})
            del record
            for site in sorted(replies):
                rep = replies[site]
                c = rep.content["config"]
                try:
                    back = xor_params(from_record(rep.content["arrays"],
                                                  expect=manifest), k_up)
                    up_ok = digest(back) == want
                    del back
                except ValueError as e:
                    up_ok, c_err = False, str(e)
                down_ok = bool(c.get("match", False))
                rtt = took[site]
                handler = float(c.get("handler-s", float("nan")))
                down_s = float(c.get("received-at", float("nan"))) - t_sent
                per_site[site].append(rtt)
                log(f"debug trip {trip}/{trips} {self.name(site)}: {mb:.0f} MB down + "
                    f"{mb:.0f} MB up in {rtt:.1f}s ({2 * mb / rtt:.1f} MB/s overall); "
                    f"site got it after ~{down_s:.1f}s (needs synced clocks), "
                    f"site-side handling {handler:.1f}s; sha256 down "
                    f"{'OK' if down_ok else 'MISMATCH'}, up {'OK' if up_ok else 'MISMATCH'}")
                if not (down_ok and up_ok):
                    self.agg.abort(0, "debug", [
                        f"debug trip {trip}/{trips} to {self.name(site)}: weights "
                        f"corrupted in transit (sha256 down "
                        f"{'OK' if down_ok else 'MISMATCH'}, up "
                        f"{'OK' if up_ok else 'MISMATCH'})"
                    ])
            del replies
        for site, rtts in sorted(per_site.items()):
            log(f"debug round {self.name(site)}: {len(rtts)} round trips, "
                f"min {min(rtts):.1f}s / median {sorted(rtts)[len(rtts) // 2]:.1f}s / "
                f"max {max(rtts):.1f}s per {2 * mb:.0f} MB")
        event(f"DEBUG ROUND PASSED: {trips} verified round trips to every site — "
              f"starting training", GREEN)

    # ---- finish ----

    def finish(self, status, reason=""):
        """Tell every reachable site the run is over so its SuperNode exits."""
        sites = [s for s in self.participants if self.node_of.get(s) in self.online_nodes()]
        if not sites:
            return
        cfg = ConfigRecord({"status": status, "reason": reason[:2000]})
        msgs = [Message(RecordDict({"config": cfg}), dst_node_id=self.node_of[s],
                        message_type="query.finish", group_id="finish",
                        ttl=FINISH_WAIT_S) for s in sites]
        try:
            ids = list(self.grid.push_messages(msgs))
            deadline = time.time() + FINISH_WAIT_S
            got = 0
            while got < len(ids) and time.time() < deadline:
                got += len(list(self.grid.pull_messages(reply_to_message_ids=ids)))
                time.sleep(POLL_S)
            log(f"told {got}/{len(ids)} site(s) the run is {status}")
        except Exception as e:
            log(f"could not notify sites that the run is {status}: {e}")


# ---------------------------------------------------------------- main

@app.main()
def main(grid: Grid, context: Context) -> None:
    rc, sites_cfg = split_run_config(context.run_config)
    defaults = pyproject_defaults()

    num_rounds   = int(rc["num-server-rounds"])
    min_nodes    = int(rc["min-nodes"])
    lr           = float(rc["lr"])
    weight_decay = float(rc["weight-decay"])
    local_epochs = int(rc["local-epochs"])
    batch_size   = int(rc["batch-size"])
    trial_tag    = str(rc["trial-tag"])

    backbone = str(rc.get("backbone", "resnet")).strip().lower()
    if backbone not in BACKBONES:
        raise SystemExit(
            f"run-config 'backbone' must be one of {list(BACKBONES)}, got {backbone!r}"
        )

    save_round_weights = as_bool(rc.get("save-round-weights", False), "save-round-weights")
    save_every = int(rc.get("save-round-weights-every", 1))
    if save_every < 1:
        raise SystemExit("run-config 'save-round-weights-every' must be >= 1")

    retfound_weights = str(rc.get("retfound-weights", "")).strip()
    retfound_finetune = as_bool(rc.get("retfound-finetune", True), "retfound-finetune")
    retfound_layer_decay = float(rc.get("retfound-layer-decay", 0.75))
    # SGD and AdamW live on different LR scales, and layer decay divides the
    # early layers by 0.75^25 on top of that, so retfound cannot reuse `lr`.
    retfound_lr = float(rc.get("retfound-lr", 1e-3))
    retfound_wd = float(rc.get("retfound-weight-decay", 0.05))

    round_timeout = float(rc.get("round-timeout-s", DEFAULT_ROUND_TIMEOUT_S))
    hb_timeout = float(rc.get("heartbeat-timeout-s", DEFAULT_HEARTBEAT_TIMEOUT_S))
    debug_trips = int(rc.get("debug-round-trips", 5))

    # debug: predict vertically flipped vs not instead of MS vs control
    flip_test = as_bool(rc.get("flip-test", False), "flip-test")
    if flip_test:
        num_rounds = int(rc.get("flip-test-rounds", 5))
        if "flip" not in trial_tag.lower():   # never mixes with the real results
            trial_tag = f"{trial_tag}_fliptest"

    if backbone == "retfound":
        # Clients are overwritten with the server's global weights before their
        # first gradient step, so the server's copy is the only one that seeds
        # the federation.
        if not retfound_weights:
            raise SystemExit(
                "backbone=retfound requires 'retfound-weights' in the run-config "
                "— the server's checkpoint is what seeds every site."
            )
        if not os.path.isfile(retfound_weights):
            raise SystemExit(
                f"retfound-weights does not exist: {retfound_weights}"
            )
        # lr/weight-decay are the SGD numbers for the resnet. Refuse rather than
        # silently ignore them, so nobody sets lr= and wonders why it did nothing.
        ignored = sorted(k for k in ("lr", "weight-decay")
                         if k in defaults and rc.get(k) != defaults[k])
        if ignored:
            raise SystemExit(
                f"backbone=retfound ignores {ignored} — those are the resnet's SGD "
                f"settings. Use retfound-lr / retfound-weight-decay instead."
            )
        # the client-side optimizer settings travel in the train config
        lr, weight_decay = retfound_lr, retfound_wd

    output_dir = RESULTS_ROOT / trial_tag
    tb_dir = TB_ROOT / trial_tag
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(tb_dir, exist_ok=True)

    setup_logging(output_dir)

    import flwr
    log("=" * 60)
    log(f"torch  {torch.__version__}")
    log(f"numpy  {np.__version__}")
    log(f"flwr   {flwr.__version__}")
    log(f"python {platform.python_version()}")
    log(f"host   {platform.node()}")
    log(f"run id {context.run_id}")
    if os.environ.get("FL_DEBUG_LOG"):
        log(f"connection log {os.environ['FL_DEBUG_LOG']}")
    log("=" * 60)
    if flip_test:
        event(f"FLIP TEST: sites ignore MS/control and classify vertically flipped "
              f"(1) vs not (0) — {num_rounds} rounds", CYAN)
    log(f"trial={trial_tag} backbone={backbone} lr={lr} wd={weight_decay} "
        f"epochs={local_epochs} bs={batch_size} rounds={num_rounds} "
        f"min_nodes={min_nodes}")
    if backbone == "retfound":
        log(f"retfound weights={retfound_weights} finetune={retfound_finetune} "
            f"layer_decay={retfound_layer_decay} "
            f"input={RETFOUND_INPUT_HW[0]}x{RETFOUND_INPUT_HW[1]}")
    log(f"results  -> {output_dir}")
    log(f"tensorboard -> {tb_dir}")
    log(f"round_timeout={round_timeout}s heartbeat_timeout={hb_timeout}s, "
        f"abort-on-first-failure enabled, debug round {debug_trips} trip(s)")

    names = SiteNames(sites_cfg)
    for sid in sites_cfg:
        log(f"configured site '{sid}' -> {names.name(sid)}")

    ref_model, model_spec = build_model(
        backbone,
        weights_path=retfound_weights or None,
        finetune=retfound_finetune,
        input_hw=RETFOUND_INPUT_HW,
    )
    reference = OrderedDict(
        (k, v.detach().cpu().numpy().copy())
        for k, v in ref_model.state_dict().items()
    )
    manifest = manifest_of(reference)
    n_bytes = sum(v.nbytes for v in reference.values())
    source = "ImageNet weights" if backbone == "resnet" else Path(retfound_weights).name
    log(f"global model initialised from {source} "
        f"({len(reference)} tensors, {n_bytes / 1024**2:.0f} MB per transfer)")
    fp = encoder_fingerprint(ref_model)
    if fp is not None:
        # a random-init ViT-L sits near 0.026; a loaded checkpoint does not
        log(f"encoder fingerprint (mean |blocks.0.attn.qkv.weight|) = {fp:.6f}")
        model_spec["encoder_fingerprint"] = fp
    del ref_model

    # the model description every message carries, so each ClientApp process
    # builds exactly this layout
    spec_config = {
        "backbone": model_spec["backbone"],
        "finetune": bool(model_spec.get("finetune", True)),
        "manifest": json.dumps(manifest),
        "num_rounds": num_rounds,
        "trial_tag": trial_tag,
        "flip_test": flip_test,
    }
    if model_spec.get("input_hw"):
        spec_config["input_hw"] = [int(x) for x in model_spec["input_hw"]]
    if model_spec.get("encoder_fingerprint") is not None:
        spec_config["encoder_fingerprint"] = float(model_spec["encoder_fingerprint"])

    if save_round_weights:
        saved = [r for r in range(1, num_rounds + 1)
                 if r % save_every == 0 or r == num_rounds]
        n_files = 1 + sum(
            len(sites_cfg) + 1
            + (1 if r > 1 and not ((r - 1) % save_every == 0) else 0)
            for r in saved
        )
        log(f"save-round-weights on, every {save_every} round(s) "
            f"({len(saved)} rounds): {n_files} files, "
            f"~{n_files * n_bytes / 1024**3:.1f} GB -> {output_dir / 'round_weights'}")

    agg = Aggregator(output_dir, tb_dir, dict(rc), min_nodes, names,
                     save_round_weights=save_round_weights,
                     save_every=save_every, num_rounds=num_rounds)
    agg.save_initial_weights(reference)

    tokens = {sid: e["token"] for sid, e in sites_cfg.items()}
    fed = Federation(grid, agg, names, tokens, min_nodes, round_timeout, hb_timeout)

    # filled in once every participant has joined and reported its class counts
    caps = {"train_per_class": None, "val_total": None}

    def with_caps(d):
        if caps["train_per_class"] is not None:
            d["max_per_class_train"] = int(caps["train_per_class"])
        if caps["val_total"] is not None:
            d["max_val_total"] = int(caps["val_total"])
        return d

    def fit_config(server_round: int):
        return with_caps({
            **spec_config,
            "server_round": server_round,
            "lr": lr,
            "weight_decay": weight_decay,
            "epochs": local_epochs,
            "batch_size": batch_size,
            "layer_decay": retfound_layer_decay,
        })

    def eval_config(server_round: int):
        return with_caps({
            **spec_config,
            "server_round": server_round,
            "batch_size": batch_size,
            "last_round": server_round == num_rounds,
        })

    def resolve_train_cap():
        cap, detail = train_cap_from_counts(fed.site_counts, fed.participants, names)
        if cap is None:
            event(f"no common train cap: {detail} — each site will fall back to "
                  f"balancing against its own minority class", RED)
            return
        caps["train_per_class"] = cap
        for sid, own in sorted(detail.items()):
            log(f"  {names.name(sid)}: minority class has {own} images")
        event(f"train cap set to {cap} images per class "
              f"({2 * cap} per epoch at every site)", CYAN)

    def resolve_val_cap():
        cap, detail = val_cap_from_counts(fed.site_val_counts, fed.participants, names)
        if cap is None:
            event(f"no common val size: {detail} — each site will validate on "
                  f"its whole val split", RED)
            return
        caps["val_total"] = cap
        for sid, own in sorted(detail.items()):
            log(f"  {names.name(sid)}: val split has {own} images")
        event(f"val size set to {cap} images at every site (fixed subset, "
              f"same images every round)", CYAN)

    def run_rounds():
        global_params = reference
        for rnd in range(1, num_rounds + 1):
            agg.start_round(rnd)
            record = to_record(global_params)
            cfg = ConfigRecord(fit_config(rnd))
            replies, _ = fed.exchange(
                rnd, "fit", "train",
                {s: RecordDict({"arrays": record, "config": cfg})
                 for s in fed.participants})
            del record

            results = []
            for site, rep in sorted(replies.items()):
                try:
                    params = from_record(rep.content["arrays"], expect=manifest)
                    m = rep.content["metrics"]
                    n = int(m["num-examples"])
                except Exception as exc:
                    agg.abort(rnd, "fit", [
                        f"{names.name(site)} sent a malformed fit reply: "
                        f"{type(exc).__name__}: {exc}"
                    ])
                metrics = {"site": site, "loss": float(m["loss"]),
                           "accuracy": float(m["accuracy"]), "auc": float(m["auc"])}
                results.append((site, n, params, metrics))
            del replies
            if len(results) < min_nodes:
                agg.abort(rnd, "fit", [
                    f"only {len(results)} of {min_nodes} expected client(s) "
                    f"returned a result for round {rnd} fit"
                ])
            new_params = agg.aggregate_fit(rnd, results, reference)
            # drop the per-site weight copies (~1.2 GB each for the ViT) before
            # evaluate starts
            del results
            global_params = new_params

            agg.start_evaluate(rnd)
            record = to_record(global_params)
            cfg = ConfigRecord(eval_config(rnd))
            replies, _ = fed.exchange(
                rnd, "evaluate", "evaluate",
                {s: RecordDict({"arrays": record, "config": cfg})
                 for s in fed.participants})
            del record

            ev = []
            for site, rep in sorted(replies.items()):
                m = rep.content["metrics"]
                ev.append((site, float(m["loss"]), int(m["num-examples"]),
                           {"site": site, "loss": float(m["loss"]),
                            "accuracy": float(m["accuracy"]),
                            "auc": float(m["auc"])}))
            if len(ev) < min_nodes:
                agg.abort(rnd, "evaluate", [
                    f"only {len(ev)} of {min_nodes} expected client(s) "
                    f"returned a result for round {rnd} evaluate"
                ])
            agg.aggregate_evaluate(rnd, ev)

        agg.write_outputs(num_rounds, status="finished")

    phase = {"round": 0, "name": "join"}
    try:
        fed.wait_for_sites(spec_config)
        resolve_train_cap()
        resolve_val_cap()
        phase["name"] = "debug"
        fed.debug_round(reference, manifest, debug_trips)
        phase["name"] = "rounds"
        run_rounds()
    except RunAborted as exc:
        fed.finish("aborted", str(exc))
        print(paint(str(exc), RED), file=sys.stderr, flush=True)
        raise SystemExit(1)
    except KeyboardInterrupt:
        reasons = ["interrupted (SIGINT) — `flwr stop`, Ctrl-C, or the SuperLink "
                   "shutting down"]
        try:
            agg.abort(len(agg.history["round"]), phase["name"], reasons)
        except RunAborted:
            pass
        fed.finish("aborted", reasons[0])
        raise SystemExit(130)
    except SystemExit:
        raise
    except BaseException as exc:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        reasons = [f"server-side {type(exc).__name__}: {exc}\n{tb}"]
        try:
            agg.abort(len(agg.history["round"]), phase["name"], reasons)
        except RunAborted:
            pass
        fed.finish("aborted", f"server-side {type(exc).__name__}: {exc}")
        raise SystemExit(1)

    event(f"run {trial_tag} finished — best val AUC {fmt(agg.best_val_auc)} "
          f"at round {agg.best_round}", GREEN)
    fed.finish("done")
    agg.writer.close()
