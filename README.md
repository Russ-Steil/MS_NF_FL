# MS_NF_FL — Federated OCT MS Classifier

Cross-institution federated learning for **Multiple Sclerosis (MS) vs. control** classification
from OCT B-scans. Each participating site trains locally on its own data and shares only model
weights and scalar metrics with a central server — raw images, per-sample labels, and probabilities
never leave the site.

Two backbones are available, selected by `backbone` in the run config
(see [Choosing a backbone](#choosing-a-backbone)):

| `backbone` | Model | Input | Optimizer | Per-round transfer |
|---|---|---|---|---|
| `resnet` (default) | ResNet50, ImageNet weights | 512x1024 | SGD + momentum | ~95 MB |
| `retfound` | RETFound ViT-L/16, MAE-pretrained on retinal images | 224x448 | AdamW + layer-wise LR decay | ~1.21 GB |

The federation runs on **[Flower](https://flower.ai) 1.45** (this is the `flwr` branch; the
`backup`/`main` branches hold the earlier stdlib-HTTPS version). Flower's SuperNodes *dial out* to
the SuperLink over HTTPS, so nothing needs to listen on an inbound port at the client sites — a
SLURM compute node that can only make outbound connections works unchanged. Weights travel in
~5 MB chunks, each retried on its own, instead of one 1.2 GB request.

Every process writes a **connection log** (`logs/connection_<role>_<stamp>.txt`) so that when a
site drops, the log at that site says why — see [Connection debugging](#connection-debugging).

## How it works

```
                 ┌──────────────────────────────────────┐
                 │ run_server.py  →  Flower SuperLink   │
                 │ one HTTPS port (:9092), Fleet API    │
                 │ fl_server.py (ServerApp):            │
                 │  join → caps → debug round → rounds  │
                 │  FedAvg, per-site metrics, TB, ckpts │
                 └──────────────────┬───────────────────┘
          pull messages + weights ▲ │ ▲ push replies + weights
                (outbound HTTPS)  │ ▼ │
         ┌────────────────────────┴┐  ┌┴─────────────────────────┐
         │ run_supernode.py        │  │ run_supernode.py         │
         │  → Flower SuperNode     │  │  → Flower SuperNode      │
         │  fl_client.py ClientApp │  │  fl_client.py ClientApp  │
         │  site = ucd             │  │  site = unipd            │
         └─────────────────────────┘  └──────────────────────────┘
```

`flwr run` (in `run_trial.sh`) bundles the `*.py` files and `pyproject.toml` into a Flower App
Bundle and ships it to the SuperLink and on to every SuperNode, so **both sites always run the
server's copy of the code**. Data, caches, results, certificates and keys are never in the bundle.

The backbone is chosen **once, on the server**. Every message to a site carries the backbone, the
input resolution and the server's reference state-dict manifest; the site builds to match and
refuses to continue if its own layout differs. This matters because FedAvg pairs tensors
positionally by name — two sites on different `timm` versions would otherwise disagree silently,
which is why both sites install the exact versions in `uv.lock`.

On joining (`query.join`), each site reports its token and its per-class train and val image counts.
Once every site has joined the server picks the
**per-class training cap**: the smallest minority-class count across sites. Every
client then draws exactly that many images *per class* on each epoch, so all
sites train on the same number of images and the same 50/50 class balance, and
no site dominates the `num_examples`-weighted FedAvg.

On joining, each client reports its per-class training image counts in the
`POST /join` metadata. Once every site is connected the server picks the
**per-class training cap**: the smallest minority-class count across sites. Every
client then draws exactly that many images *per class* on each epoch, so all
sites train on the same number of images and the same 50/50 class balance, and
no site dominates the `num_examples`-weighted FedAvg.

The subset is **redrawn every epoch**, so a large site still works through all of
its data over the course of the run — nothing is permanently discarded. The site
that sets the cap trains on everything it would have anyway.

Validation is capped too, differently. Each client also reports its val class
counts, and the server sets the **val size** to the smallest whole val split across
sites. The site that sets it validates on its entire val split; a larger site
validates on a **fixed** subset of that size — class-stratified (its own class
ratio is kept), drawn once with a fixed seed (`VAL_SUBSET_SEED` in
`downsampler.py`) and identical every round and every run. Since the global val
metrics are weighted by each site's val size, this weights the sites equally, so
the larger site no longer dominates the best-val-AUC model selection.

If a client joins without reporting counts, the server logs a warning and leaves
the run uncapped; each site then falls back to balancing against its own minority
class (train) and validating on its whole val split (val).


Before round 1 comes the **debug round**: the global (RETFound) weights make `debug-round-trips`
(default 5) full round trips server → site → server. Each direction is XOR-masked with its own byte
so no chunk can be served from Flower's content-addressed cache — every trip really moves 1.2 GB
down and 1.2 GB back up — and both ends check the SHA-256 of the unmasked weights. Each trip is
timed per site (`log.log`). A corrupted or broken transfer aborts the run here, with a named reason,
instead of halfway through training.

Each federated round:

1. The server sends a `train` message (global weights + config) to every site.
2. Each site trains locally for `local-epochs` and replies with its updated weights plus scalar
   train metrics.
3. The server aggregates the weights with weighted **FedAvg** (weighted by each site's
   `num_examples`).
4. The server sends an `evaluate` message with the new global weights; each site evaluates on its
   local validation set and replies with scalar validation metrics.
5. The server aggregates validation scalars, logs to TensorBoard/CSV, and checkpoints the model.

The SuperNode runs a fresh ClientApp process for each message, which rebuilds the datasets and the
model and loads the weights it was sent. Nothing carries over between rounds that did not before:
the optimizer was already rebuilt every round and the train subset is drawn unseeded.

The server aggregates loss/accuracy/AUC into weighted global scalars **and** keeps them broken out
per site. **All AUCs are computed locally by each client on its own validation set** — there is no
pooled/global ROC, because probabilities are never shared.

### Privacy & security notes

- The server never receives per-sample labels or probabilities — only scalar summaries
  (`loss`, `accuracy`, `auc`, `n`) per site.
- Weights are exchanged as a Flower `ArrayRecord` (plain arrays, no pickle) and checked against the
  receiver's own state-dict manifest (names, order, shapes) before use.
- All traffic is TLS (see [TLS certificates](#tls-certificates)). Each site's token
  (`sites.<id>.token` in `pyproject.toml`, passed by the site as `FL_TOKEN`) is checked at join; a
  SuperNode with an unknown token is ignored.
- Flower 1.45 serves its Fleet, Control and Runtime APIs on one port. The Control API submits runs
  — i.e. executes code on the server — so `run_server.py` refuses everything except the Fleet API
  and `/health` to non-loopback addresses (logged as `[GUARD]`). `flwr run` therefore only works
  from the server itself.

### Failure policy

The run is fail-fast. The first client error, any round returning fewer results than `min-nodes`,
a round timeout, or a site that stays offline longer than `heartbeat-timeout-s` aborts the whole
run. Flower flags a site offline after ~60 s without a SuperNode heartbeat; the server logs that
moment at once (`went OFFLINE ... during round N fit`) and logs it again if the site comes back. The
abort reason names the site and is written to `failure.log` and `final_metrics.json`. The sites are
told and their SuperNodes exit with code 1 (0 after a finished run).

## Files

| File | Role |
|---|---|
| `fl_server.py` | Flower ServerApp: join, caps, debug round, FedAvg rounds, liveness tracking, TensorBoard/CSV logging, checkpointing |
| `fl_client.py` | Flower ClientApp: join (model + layout check), debug echo, train, evaluate, finish |
| `fl_common.py` | State-dict ⇄ `ArrayRecord` conversion with manifest validation, SHA-256 digest, FedAvg, console helpers |
| `fl_debug.py` | Connection diagnostics behind the `logs/connection_*.txt` files (see [Connection debugging](#connection-debugging)) |
| `run_server.py` | Starts the Flower SuperLink with the connection log and the Fleet-only guard |
| `run_supernode.py` | Starts a site's Flower SuperNode with the connection log and network probe; takes the old `fl_client.py` flags |
| `model.py` | `build_model()` — the single factory both backbones go through, plus the RETFound checkpoint remap/pos-embed interpolation |
| `train.py` | Local `train` / `evaluate` loops, `safe_auc`, metric/stat helpers, plotting (loss/AUC/ROC/confusion) |
| `my_datasets.py` | `UniversalOCTDataset` (on-the-fly crop/resize) and `CachedOCTDataset` (reads pre-cached `.pt` tensors); train/val transforms |
| `cache_images.py` | One-time pre-caching of OCT images to uint8 tensors (bakes in crop + resize) to remove PIL decode from the training loop |
| `downsampler.py` | `_BalancedDownsampler` — draws an equal, capped number of training images per class each epoch; `fixed_subset_indices` — the fixed, stratified val subset |
| `visualization/visualize_trajectory.py` | Post-hoc report: weight-space trajectory (PCA), site update alignment, per-round metrics (see [Visualization](#visualization)) |
| `entropy_uq.py` | Youden-threshold + entropy uncertainty analysis used by `inference.py` (threshold picked on `--val-split`, applied to `--split`; written to `<out-dir>/youden` and `youden_patient`) |
| `pyproject.toml` / `uv.lock` | Dependencies (exact versions locked for both sites) and the Flower app config |
| `*.sh` | Launch scripts (see below) |

### Sites and data layout

Two sites are configured out of the box: `ucd` (University of Denver) and `unipd` (University of
Padova). The UniPD images get a 500px left crop (`CROP_LEFT` in `cache_images.py` / a 400px crop in
the on-the-fly transform) to remove a side panel; UCD images are used as-is.

Data is expected in an ImageFolder layout, one class subdirectory per label:

```
<data-path>/train/<class>/*.png
<data-path>/val/<class>/*.png
```


## Installation

The environment is managed with [uv](https://docs.astral.sh/uv/) — no pyenv, no pip. On each
machine (server, UCD, UniPD):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # once
uv sync --frozen                                    # creates .venv/ from uv.lock
```

`uv sync --frozen` installs exactly the versions in `uv.lock` (Python 3.11, flwr 1.45.0, torch,
timm, …), so the two sites cannot drift apart. The launch scripts use `uv run --frozen …`, which
runs inside that environment. `uv sync --frozen --extra viz` adds plotly for the visualization.

## Configuration

All run configuration lives in `pyproject.toml` under `[tool.flwr.app.config]`:

```toml
[tool.flwr.app.config]
num-server-rounds = 300
min-nodes = 2
lr = 0.0005                      # resnet only (SGD)
weight-decay = 0.0001            # resnet only (SGD)
local-epochs = 10
batch-size = 4
trial-tag = "nonretina_matched_10122026"
save-round-weights = false
save-round-weights-every = 1

backbone = "retfound"            # "resnet" or "retfound"
retfound-weights = ""            # required when backbone = "retfound"
retfound-finetune = true         # false freezes the encoder (fc_norm + head only)
retfound-lr = 0.001              # AdamW
retfound-weight-decay = 0.05
retfound-layer-decay = 0.75

round-timeout-s = 7200           # per round phase
heartbeat-timeout-s = 300        # how long a site may stay offline before the run aborts
debug-round-trips = 5            # pre-training weight round trips; 0 disables

sites.ucd.display-name = "University of Denver"
sites.ucd.token = "..."
sites.unipd.display-name = "University of Padova"
sites.unipd.token = "..."
```

Any value can be overridden with `--run-config` in `run_trial.sh`. The syntax is TOML, so string
values need double quotes: `trial-tag="my_trial" backbone="retfound" batch-size=4`.

### Choosing a backbone

In `run_trial.sh`:

```bash
# ResNet50
--run-config 'backbone="resnet" trial-tag="my_trial" lr=0.001'

# RETFound ViT-L
--run-config 'backbone="retfound"
  retfound-weights="/path/to/retfound_oct.safetensors"
  retfound-lr=0.001 trial-tag="my_retfound_trial"'
```

`retfound-weights` is **required** for a RETFound run. Clients are overwritten with
the server's global weights before their first gradient step, so the server's
checkpoint is the only one that seeds the federation — without it every site would
train a randomly initialised ViT-L and nothing would say so. The server logs an
encoder fingerprint at startup so a random init is visible in `log.log`.

The RETFound checkpoint ships in HuggingFace `ViTModel` key naming with a square
14x14 positional embedding; `model.py` renames the keys to timm's layout and
bicubically interpolates the grid to 14x28 for the 224x448 input. Loading raises
rather than warns if fewer than 24 transformer blocks match.

`retfound-lr` and `retfound-weight-decay` are deliberately separate from `lr` and
`weight-decay`: those are SGD-scale numbers, and layer decay divides the early
layers by `0.75^25` on top of whatever it is given. Reusing `lr = 5e-4` would leave
`patch_embed` at an effective `4e-7`.

Each site may pass its own `--weights-path` (UniPD's copy need not be where the
server's is). It does not seed training — the client fingerprints it and compares
against the server's, so a site holding a different checkpoint fails at startup
instead of quietly contributing mismatched updates.

**Operational notes for a RETFound run:**

- ~3.6 GB moves per client per round. Measure the link before committing to 60
  rounds — at 10 Mbit/s that is ~48 min/round and will exceed `round-timeout-s`.
- Clients need **≥24 GB of host RAM** (not GPU): each weight exchange transiently
  holds ~3.6 GB. A SLURM job submitted with `--mem=8G` OOMs mid-round and the
  server reports it as a heartbeat drop.
- `batch-size` is one global value, so the smallest GPU across the sites sets it.
  `bs=16` needs ~15 GB of VRAM at 224x448. A site with a smaller GPU can call
  `set_grad_checkpointing(True)` locally — it does not change the state dict, so
  it cannot break FedAvg.
- Frozen mode (`retfound-finetune=false`) still ships the full 1.21 GB state dict
  each round to update a few thousand trainable weights.


Server output paths are set at the top of `fl_server.py` (`RESULTS_ROOT`, `TB_ROOT`).

## Usage

### 1. (Optional) Pre-cache images at each site

Removes PIL decode + resize from the training loop. Run once per site. The cache records a
`manifest.json`; the client refuses to train against a cache whose crop/image-size disagrees with
the run.

```bash
python cache_images.py \
  --site ucd \
  --data-path /path/to/data \
  --cache-path /path/to/cache/ucd_512 \
  --image-size 512 \
  --workers 16
```

See `cache_images_ucd.sh` / `cache_images_unipd.sh` for examples.


### 2. Start the server

```bash
./run_trial.sh
```

This starts the SuperLink on :9092 (`run_server.py`), submits the run with `flwr run`, streams the
server log to the terminal, and stops the SuperLink when the run ends. The run waits for
`min-nodes` sites to join, then does the debug round, then trains. Run it inside `tmux`/`screen`.

### 3. Start each site

```bash
./run_ucd_client.sh        # on ophlappc10
./run_unipd_client.sh      # at Padova (SLURM node)
```

which run, e.g.:

```bash
FL_TOKEN=<site token> uv run --frozen python run_supernode.py \
  --site ucd \
  --data-path /path/to/data \
  --cache-path /path/to/cache/ucd_512 \
  --server 140.226.4.75:9092 \
  --ca-cert certs/ca.crt \
  --trial-tag my_trial \
  --gpu-index 0
```

A site can start before or after `run_trial.sh`. `--site` must match a `sites.<id>` entry and
`$FL_TOKEN` that site's token. Omit `--cache-path` to decode images on the fly from `--data-path`.
`--server` also accepts the old `https://host:port` form.

Nothing about the architecture is passed here — every message from the server carries it. The
optional `--weights-path` points at this site's own RETFound checkpoint and is used to verify it
matches the server's, not to initialise training.

When the run finishes each site writes its own copy of the final global weights to
`runs/fl_clients/<site>/<trial>/model_federated_final.pth`, or to `--save-path`. Nothing extra is
transferred: it is saved from the last round's evaluate message, so the file is identical to the
server's. Worth redirecting on a retfound run — it is ~1.2 GB.

## Connection debugging

Every launcher writes one plain-text log per start, in `logs/`:

| File | Written by |
|---|---|
| `logs/connection_server_<stamp>.txt` | `run_server.py` (the SuperLink, plus the ServerApp's output) |
| `logs/connection_ucd_<stamp>.txt` | `run_supernode.py --site ucd` (SuperNode + every ClientApp it ran) |
| `logs/connection_unipd_<stamp>.txt` | `run_supernode.py --site unipd` |

Each line is timestamped and tagged. When a site drops, read **that site's** log around the time
the server printed `went OFFLINE`:

| Tag | What it records |
|---|---|
| `[DIAGNOSIS]` | One-line verdict for each failure (rate-limited) — start here |
| `[PROBE]` | Sites only: a fresh TCP connect + TLS handshake + `GET /health` against the SuperLink every 30 s, independent of Flower. Logs the moment it becomes unreachable, the outage length when it comes back, a change of local source IP (VPN/DHCP), and a latency summary every ~5 min |
| `[flwr:DEBUG]` / `[http:DEBUG]` | Every HTTP attempt Flower retried and every failed TCP connect / TLS handshake / read beneath it, with the exception |
| `[PEER]` | Server only: per-IP Fleet traffic — failed requests, a site hanging up mid-request, a site silent for > 45 s (heartbeats are every ~25 s) and how long until it came back, a traffic summary every 10 min |
| `[SYSTEM]` | Every minute: process + children RSS, host and cgroup memory, GPU memory, and (on SLURM) the time left on the job |
| `[SIGNAL]` / `[EXIT]` / `[CRASH]` | Every signal received, uncaught exceptions in any thread, and how the process ended (`SESSION END: …`) |
| `[PREVIOUS]` | At startup: whether the previous log for this role ended without an exit record — i.e. that process was SIGKILLed |
| `[GUARD]` | Server only: non-loopback requests to anything but the Fleet API, refused |
| `[console]` | Everything printed by the process and its children (training progress, Flower INFO) |
| `[transfer]` | Sites only: % progress of every weight download/upload (every 10 %, with MB/s and ETA), `NO DATA for …` if no chunk moves for 60 s, and the total time. The server terminal shows the same per site (`University of Padova download [####......] 40% …`), counted by the SuperLink chunk by chunk |

What the diagnoses mean:

| `[DIAGNOSIS]` | Meaning | Usual cause |
|---|---|---|
| `TIMEOUT` | SYN got no answer at all | Firewall **DROP** rule, or the network path is down |
| `UNREACHABLE` | ICMP host-unreachable / admin-prohibited | Firewall **REJECT** rule (firewalld's default) or routing |
| `REFUSED` | TCP RST | SuperLink not running, or a REJECT-with-reset rule |
| `RESET` / `BROKEN_PIPE` / `PEER_CLOSED` | Established connection killed | Firewall/NAT/proxy dropped its state (idle/session timeout, DPI), or the server died |
| `STALL` | Connected, but data stopped flowing | Path stalled or a middlebox black-holed the flow |
| `TLS_CERT` / `TLS` | Handshake failed / certificate swapped | Wrong CA, or a TLS-inspecting firewall |
| `NODE_FORGOTTEN` | SuperLink answers 401 to heartbeats | The SuperLink was restarted (its state is in memory) |
| `ABRUPT_KILL` | Previous log ends with no exit record | SIGKILL: OOM killer, SLURM hard kill (memory/walltime), node crash. Check the last `[SYSTEM]` lines, `sacct -j <job> -o JobID,State,ExitCode,MaxRSS,Elapsed`, `dmesg -T \| grep -i oom` |

`SIGTERM` in `[SIGNAL]` means `scancel`, the SLURM walltime, or a shutdown. `SIGHUP` means the
terminal/SSH session closed; it is logged and **ignored**, so a dropped SSH session no longer kills
a site (output keeps going to the log). `kill -USR1 <pid>` dumps every thread's stack into the log,
for a process that seems hung.

A firewall problem typically shows as `[PROBE] SuperLink UNREACHABLE — TCP failed after 10000ms`
with `TIMEOUT` (DROP) or `UNREACHABLE` (REJECT) at the site, at the same time as `[PEER] … SILENT`
on the server — while the site's `[SYSTEM]` lines look normal and there is no `[SIGNAL]`. A site
killed by memory or SLURM instead shows a clean probe history, then the log simply stops, and the
next start reports `ABRUPT_KILL`.

## TLS certificates

All traffic is TLS. The SuperLink is started with `certs/server.crt` / `certs/server.key` and the
sites verify it against `--ca-cert` (default `certs/ca.crt`). The site tokens are checked at join,
as a second factor.

The certificates and tokens are **the same as in `MS_FL_DEBUG`**, so Padova uses one `ca.crt` and
one token for both repos. The files in `certs/` are:

- `ca.crt`: public. Sites verify the server against it with `--ca-cert`, which defaults to
  `certs/ca.crt`. It is the only file Padova needs.
- `server.crt` and `server.key`: the server's certificate and key. The certificate's
  subjectAltName covers `IP:140.226.4.75` and `IP:127.0.0.1`. `*.key` is gitignored, so never
  commit or send it.

The CA's private key (`ca.key`) lives only in `MS_FL_DEBUG/certs/`. See that repo's README for the
`openssl` commands that regenerate the certificates.

To check from Padova:

```bash
openssl s_client -connect 140.226.4.75:9092 -CAfile certs/ca.crt </dev/null | grep -E "Verify return|Protocol"
curl --cacert certs/ca.crt https://140.226.4.75:9092/health
```

## Outputs

Per trial, under `RESULTS_ROOT/<trial-tag>/`:

- `model_federated_final.pth` — latest aggregated global weights
- `model_best_val_auc.pth` — best checkpoint by weighted validation AUC
- `metrics_global.csv`, `metrics_per_site.csv` — per-round metrics
- `loss_curves.png`, `auc_curves.png` — training curves
- `final_metrics.json` — full history, best round, and (on failure) the abort reason
- `log.log`, `failure.log`
- `round_weights/` — only with `save-round-weights = true`: `round_000_server.pth` (the
  initial global model), then per round `round_NNN_client_<site>.pth` (each site's upload)
  and `round_NNN_server.pth` (their FedAvg). `(sites + 1) × rounds + 1` files, ~95 MB each
  for resnet and ~1.2 GB each for retfound. `save-round-weights-every = N` saves only every
  Nth round plus the last. Each saved round also writes the previous round's
  `round_NNN_server.pth`, so the trajectory plot can still draw that round's client
  updates.

TensorBoard scalars (global, per-site, and overlay comparisons) are written under `TB_ROOT/<trial-tag>/`.

Per client, under `runs/fl_clients/<site>/<trial-tag>/` (or `--save-path`):

- `model_federated_final.pth` — this site's copy of the same final weights, tagged
  with the backbone, input size and round it came from, so `inference.py` can load
  it without being told what it is
- `failure.log` — written only if this client aborted
- TensorBoard scalars for this site's local train/val metrics

## Visualization

`visualization/visualize_trajectory.py` builds a report for a finished (or running) trial,
adapted from the Flower CIFAR-10 example:

```bash
pip install plotly            # optional: inlines plotly.js so the HTML works offline
python visualization/visualize_trajectory.py                      # most recent trial
python visualization/visualize_trajectory.py --trial trial9_1e5_10e_60r
python visualization/visualize_trajectory.py --trial <tag> --out-dir /some/other/dir
```

Written to the trial directory (or `--out-dir`):

- `<trial>_report.html` — interactive page: 3D trajectory, alignment, metric panels, round slider
- `trajectory_3d.png` — static version of the trajectory
- `trajectory_pca.csv` — PC1–3 coordinates of every checkpoint
- `client_similarity.csv` — per-round cosine similarity of the site update deltas

What it shows:

- **Trajectory through weight space** — every `round_weights/` checkpoint projected onto
  the same 3 principal components. The global model's path runs in black; dotted arrows
  go from the global model of round r−1 to each site's upload in round r.
- **Site update alignment** — cosine similarity of (site upload − previous global) between
  sites, per round, in the full weight space. Positive means the sites pull the model the
  same way; near zero or negative means their data disagree.
- **Metric panels** — from `metrics_global.csv` / `metrics_per_site.csv`: the global model
  on each site's validation set, and each site's update on its own training data. There is
  no shared test set (images never leave a site), so per-site lines are on different data
  and are not comparable to each other.

The trajectory and alignment panels need a run made with `save-round-weights = true`;
without `round_weights/` the report still renders the metric panels. Checkpoints are
memory-mapped and reduced chunk by chunk to an N×N Gram matrix, so a 60-round RETFound
run (~180 × 1.2 GB) never needs more than about 1 GB of RAM. It does read every file
once, though, so expect that run to be I/O-bound. BatchNorm running statistics are
excluded from the geometry. The script also checks that each saved server file equals
the n-weighted mean of that round's client files, and prints the result.
