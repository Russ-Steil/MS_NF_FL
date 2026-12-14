#!/usr/bin/env python3
"""
Flower ClientApp for the MS classifier.

The SuperNode at each site (started by run_supernode.py) runs one ClientApp
process per message from the server. Site-specific settings — which site this
is, where its data and cache live, its token, GPU, save path — come from the
SuperNode's --node-config, filled in by run_supernode.py.

Messages handled:
    query.join     build the model the server describes, check its layout (and,
                   with --weights-path, the RETFound fingerprint) against the
                   server's, and report the token and class counts
    query.echo     pre-training debug round: receive the global weights, verify
                   their SHA-256, send them straight back (a full 1.2 GB each
                   way for RETFound)
    train          load global weights, train local-epochs, return the update
                   plus scalar train metrics
    evaluate       load global weights, evaluate on the local val split, return
                   scalar metrics. On the last round also keep this site's copy
                   of the final global weights.
    query.finish   the run is over (done or aborted); tells run_supernode.py to
                   shut the SuperNode down

The architecture is never chosen here: every message carries the backbone,
input resolution and reference state_dict manifest, and the client builds to
match and refuses to continue if its own layout differs.

Only scalar summaries leave the site — never images, per-sample labels or
probabilities. Any failure is written to runs/fl_clients/<site>/<trial>/
failure.log and returned to the server as an error, which aborts the run with
a named reason.
"""
import gc
import json
import os
import platform
import sys
import time
import traceback
from collections import OrderedDict
from functools import wraps
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from flwr.app import ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from torch.utils.tensorboard import SummaryWriter

from downsampler import build_downsampler, fixed_subset_indices
from fl_common import (digest, from_record, manifest_of, nbytes, now_iso,
                       to_record)
from model import RETFOUND_INPUT_HW, build_model, encoder_fingerprint
from my_datasets import (UCD_Dataset, UniPD_Dataset, CachedOCTDataset,
                         get_cached_train_transform, get_cached_val_transform,
                         get_train_transform, get_val_transform,
                         read_cache_manifest, FlipTestDataset)
from train import evaluate, safe_auc, train

DATASETS = {"unipd": UniPD_Dataset, "ucd": UCD_Dataset}

app = ClientApp()


def write_failure(out_root, dataset_name, trial_tag, phase, server_round, exc):
    """Persist the traceback before the error goes back to the server."""
    out_dir = Path(out_root) / str(dataset_name) / str(trial_tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "failure.log"

    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    detail = (
        f"CLIENT ABORTED at {now_iso()}\n"
        f"  site={dataset_name} trial={trial_tag} phase={phase} round={server_round}\n"
        f"  pid={os.getpid()} ppid={os.getppid()}\n"
        f"  {type(exc).__name__}: {exc}\n{tb}"
    )
    with open(path, "w") as f:
        f.write(detail)

    print(detail, file=sys.stderr, flush=True)
    print(f"[client:{dataset_name}] failure written to {path.resolve()}",
          file=sys.stderr, flush=True)

    if torch.cuda.is_available():
        try:
            free_b, total_b = torch.cuda.mem_get_info()
            print(f"[client:{dataset_name}] gpu at failure "
                  f"free={free_b / 1024**3:.2f}GiB total={total_b / 1024**3:.2f}GiB",
                  file=sys.stderr, flush=True)
        except Exception:
            pass
    return detail


def build_datasets(dataset_name, data_path, image_size=512, cache_path=None):
    """Construct the train/val datasets once. Returns (train_ds, val_ds, workers)."""
    if cache_path:
        manifest = read_cache_manifest(cache_path)

        expected_crop = dataset_name.lower() == "unipd"
        if bool(manifest["crop"]) != expected_crop:
            raise ValueError(
                f"cache at {cache_path} was built with crop={manifest['crop']} "
                f"but site '{dataset_name}' needs crop={expected_crop}"
            )
        if int(manifest["image_size"]) != int(image_size):
            raise ValueError(
                f"cache at {cache_path} was built at image_size="
                f"{manifest['image_size']} but this run wants {image_size}"
            )

        train_dir = os.path.join(cache_path, "train")
        val_dir = os.path.join(cache_path, "val")
        print(f"[client:{dataset_name}] cached train={train_dir} val={val_dir} "
              f"(built {manifest['created_at']})")

        train_ds = CachedOCTDataset(train_dir, transform=get_cached_train_transform())
        val_ds = CachedOCTDataset(val_dir, transform=get_cached_val_transform())
        num_workers = 8
    else:
        cls = DATASETS.get(dataset_name.lower())
        if cls is None:
            raise ValueError(
                f"Unknown dataset '{dataset_name}'. Expected one of {list(DATASETS)}"
            )

        crop = dataset_name.lower() == "unipd"
        train_dir = os.path.join(data_path, "train")
        val_dir = os.path.join(data_path, "val")
        print(
            f"[client:{dataset_name}] train={train_dir} val={val_dir} crop={crop}"
        )

        train_ds = cls(
            img_dir=train_dir,
            transform=get_train_transform(image_size, crop_img=crop),
        )
        val_ds = cls(
            img_dir=val_dir, transform=get_val_transform(image_size, crop_img=crop)
        )
        num_workers = 4

    return train_ds, val_ds, num_workers


def build_loaders(train_ds, val_ds, num_workers, batch_size, max_per_class=None,
                  max_val_total=None):
    """
    Train is drawn through the balanced downsampler, capped at max_per_class
    images per class so every site trains on the same number of images per
    epoch. The subset is redrawn on each epoch.

    Val is cut to max_val_total images — the smallest val split across sites —
    so every site validates on the same number of images and the larger site no
    longer dominates the size-weighted global val metrics. The cut is a fixed,
    class-stratified subset (same images every round and every run); the site
    that sets the total keeps its whole val split. None leaves val whole.
    """
    val_idx = fixed_subset_indices(np.array(val_ds.targets), max_val_total)
    if len(val_idx) < len(val_ds):
        val_ds = torch.utils.data.Subset(val_ds, val_idx.tolist())
    sampler = build_downsampler(np.array(train_ds.targets), per_class=max_per_class)
    trainloader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler,
        num_workers=num_workers, pin_memory=True, persistent_workers=num_workers > 0
    )
    testloader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, persistent_workers=num_workers > 0
    )

    num_examples = {"trainset": len(sampler), "testset": len(val_ds)}
    return trainloader, testloader, num_examples, sampler


def _cap_from(config):
    """The server's per-class train cap, or None when it could not compute one."""
    cap = config.get("max_per_class_train")
    return None if cap is None else int(cap)


def _val_cap_from(config):
    """The server's val total (smallest val split across sites), or None."""
    cap = config.get("max_val_total")
    return None if cap is None else int(cap)


def _spec_from(config):
    """Model spec the server put in the message config."""
    return {
        "backbone": str(config.get("backbone", "resnet")),
        "finetune": bool(config.get("finetune", True)),
        "input_hw": list(config["input_hw"]) if "input_hw" in config else None,
        "manifest": json.loads(config["manifest"]) if "manifest" in config else None,
        "flip_test": bool(config.get("flip_test", False)),
        "encoder_fingerprint": (float(config["encoder_fingerprint"])
                                if "encoder_fingerprint" in config else None),
    }


def _pick_device(site, gpu_index):
    if torch.cuda.is_available():
        n_gpus = torch.cuda.device_count()
        if gpu_index >= n_gpus:
            raise ValueError(
                f"gpu_index={gpu_index} but only {n_gpus} CUDA device(s) visible"
            )
        device = torch.device(f"cuda:{gpu_index}")
        torch.cuda.set_device(device)
        free_b, total_b = torch.cuda.mem_get_info(device)
        print(
            f"[client:{site}] using {device} "
            f"({torch.cuda.get_device_name(device)}) "
            f"free={free_b / 1024**3:.2f}GiB total={total_b / 1024**3:.2f}GiB"
        )
        return device
    print(f"[client:{site}] no CUDA available, using cpu")
    return torch.device("cpu")


class OCTClient:
    """
    Two-stage construction. __init__ builds only the datasets; configure_model()
    builds the model the server described.
    """

    def __init__(self, dataset_name, data_path, trial_tag, device,
                 cache_path=None, out_root="runs/fl_clients"):
        self.model = None
        self.manifest = None
        self.backbone = "resnet"
        self.finetune = True
        self.input_hw = None
        self.dataset_name = dataset_name
        self.data_path = data_path
        self.trial_tag = trial_tag
        self.device = device
        self.cache_path = cache_path
        self._cache = {}

        self.out_root = Path(out_root)
        self.out_dir = self.out_root / self.dataset_name / trial_tag
        self._writer = None

        self.train_ds, self.val_ds, self.num_workers = build_datasets(
            dataset_name, data_path, cache_path=cache_path
        )

    @property
    def writer(self):
        if self._writer is None:
            self._writer = SummaryWriter(log_dir=str(self.out_dir))
        return self._writer

    def close(self):
        if self._writer is not None:
            try:
                self._writer.flush()
                self._writer.close()
            except Exception:
                pass
            self._writer = None

    def configure_model(self, spec, weights_path=None, check_fingerprint=False):
        """Build the model the server asked for and match the input resolution.

        Raises if the resulting state_dict does not agree with the server's
        reference manifest, which is the only thing keeping FedAvg's positional
        matching honest across two sites that may not have identical library
        versions.
        """
        self.backbone = spec["backbone"]
        self.finetune = spec["finetune"]
        input_hw = spec.get("input_hw") or RETFOUND_INPUT_HW

        print(f"[client:{self.dataset_name}] server asked for backbone="
              f"{self.backbone} finetune={self.finetune}", flush=True)

        model, _ = build_model(
            self.backbone,
            weights_path=weights_path or None,
            finetune=self.finetune,
            input_hw=input_hw,
        )

        # Both checks run while the model is still on the CPU: the manifest would
        # otherwise pull 1.2 GB back off the GPU, and the fingerprint has to be
        # reduced the same way the server reduced it to compare bit-for-bit.
        self.manifest = manifest_of(OrderedDict(
            (k, v.detach().numpy()) for k, v in model.state_dict().items()
        ))
        self._check_manifest(spec.get("manifest"))
        if check_fingerprint:
            self._check_fingerprint(spec.get("encoder_fingerprint"),
                                    encoder_fingerprint(model), weights_path)

        self.model = model.to(self.device)

        # RETFound runs at 224x448 while the cache holds 512x1024, so the second
        # resize goes in the transform. The cache itself is untouched.
        self.input_hw = tuple(input_hw) if self.backbone == "retfound" else None
        self._set_input_hw(self.input_hw)

        if spec.get("flip_test") and not isinstance(self.train_ds, FlipTestDataset):
            self.train_ds = FlipTestDataset(self.train_ds)
            self.val_ds = FlipTestDataset(self.val_ds)
            print(f"[client:{self.dataset_name}] FLIP TEST: MS/control labels "
                  f"ignored — predicting vertically flipped (1) vs not (0)",
                  flush=True)

    def _set_input_hw(self, input_hw):
        if input_hw is None:
            return
        assert not self._cache, "loaders were built before the transform was set"
        self.train_ds.transform = get_cached_train_transform(input_hw) \
            if self.cache_path else get_train_transform(
                crop_img=self.dataset_name.lower() == "unipd", input_hw=input_hw)
        self.val_ds.transform = get_cached_val_transform(input_hw) \
            if self.cache_path else get_val_transform(
                crop_img=self.dataset_name.lower() == "unipd", input_hw=input_hw)
        print(f"[client:{self.dataset_name}] model input "
              f"{input_hw[0]}x{input_hw[1]}")

    def _check_manifest(self, expected):
        """Compare our state_dict layout against the server's, name by name."""
        if not expected:
            raise RuntimeError("server sent no manifest — cannot verify the "
                               "model layout")
        ours = self.manifest
        if len(ours) != len(expected):
            raise RuntimeError(
                f"model layout differs from the server: {len(ours)} tensors "
                f"locally, {len(expected)} on the server. Most likely a timm or "
                f"torch version difference between the two sites."
            )
        diffs = [
            f"{e[0]}{list(e[1])} != {o[0]}{list(o[1])}"
            for e, o in zip(expected, ours)
            if e[0] != o[0] or list(e[1]) != list(o[1])
        ]
        if diffs:
            raise RuntimeError(
                f"model layout differs from the server in {len(diffs)} tensor(s); "
                f"first few: {diffs[:5]}. Check that both sites run the same timm "
                f"version."
            )
        print(f"[client:{self.dataset_name}] model layout matches the server "
              f"({len(ours)} tensors)", flush=True)

    def _check_fingerprint(self, expected, ours, weights_path):
        """Confirm our local RETFound is the same checkpoint the server seeded."""
        if expected is None or ours is None or not weights_path:
            return
        if abs(ours - float(expected)) > 1e-6:
            raise RuntimeError(
                f"local RETFound weights at {weights_path} differ from the "
                f"server's (fingerprint {ours:.6f} vs {float(expected):.6f}). "
                f"The sites are holding different checkpoints."
            )
        print(f"[client:{self.dataset_name}] local weights match the server's "
              f"checkpoint (fingerprint {ours:.6f})", flush=True)

    def train_class_counts(self):
        classes, counts = np.unique(np.array(self.train_ds.targets), return_counts=True)
        return {int(c): int(n) for c, n in zip(classes, counts)}

    def val_class_counts(self):
        classes, counts = np.unique(np.array(self.val_ds.targets), return_counts=True)
        return {int(c): int(n) for c, n in zip(classes, counts)}

    def _loaders(self, batch_size, max_per_class, max_val_total=None):
        key = (batch_size, max_per_class, max_val_total)
        if key not in self._cache:
            loaders = build_loaders(
                self.train_ds, self.val_ds, self.num_workers, batch_size,
                max_per_class=max_per_class, max_val_total=max_val_total
            )
            sampler, n_val = loaders[3], loaders[2]["testset"]
            print(f"[client:{self.dataset_name}] train draw "
                  f"{sampler.per_class}/class -> {len(sampler)} images per epoch "
                  f"(cap from server: {max_per_class}), val {n_val} of "
                  f"{len(self.val_ds)} images (fixed subset, cap from server: "
                  f"{max_val_total})")
            self._cache[key] = loaders
        return self._cache[key][:3]

    def _release(self):
        gc.collect()
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

    def _log_gpu(self, tag):
        if self.device.type != "cuda":
            return
        alloc = torch.cuda.memory_allocated(self.device) / 1024**3
        reserved = torch.cuda.memory_reserved(self.device) / 1024**3
        peak = torch.cuda.max_memory_allocated(self.device) / 1024**3
        print(
            f"[client:{self.dataset_name}] gpu {tag} "
            f"alloc={alloc:.2f}GiB reserved={reserved:.2f}GiB peak={peak:.2f}GiB"
        )

    def get_parameters(self):
        return OrderedDict(
            (k, v.detach().to("cpu", copy=True).numpy())
            for k, v in self.model.state_dict().items()
        )

    def set_parameters(self, record):
        params = from_record(record, expect=self.manifest)
        state_dict = OrderedDict(
            (k, torch.as_tensor(v)) for k, v in params.items()
        )
        self.model.load_state_dict(state_dict, strict=True)
        del state_dict, params
        self._release()

    def save_final(self, server_round, path=None):
        """Write this site's own copy of the final global weights.

        The model holds the round-N aggregate it just evaluated, so this is
        bit-identical to the server's model_federated_final.pth. Saved wrapped
        so the file carries the backbone and input size; load_checkpoint()
        in inference.py unwraps it.
        """
        if self.model is None:
            return None

        path = Path(path) if path else self.out_dir / "model_federated_final.pth"
        path.parent.mkdir(parents=True, exist_ok=True)

        state_dict = OrderedDict(
            (k, v.detach().to("cpu", copy=True))
            for k, v in self.model.state_dict().items()
        )
        torch.save({
            "state_dict": state_dict,
            "backbone": self.backbone,
            "input_hw": list(self.input_hw) if self.input_hw else None,
            "round": int(server_round),
            "site": self.dataset_name,
            "trial_tag": self.trial_tag,
            "saved_at": now_iso(),
        }, path)

        del state_dict
        self._release()
        return path

    def fit(self, rnd, config):
        lr = float(config["lr"])
        weight_decay = float(config["weight_decay"])
        epochs = int(config["epochs"])
        batch_size = int(config["batch_size"])
        layer_decay = float(config.get("layer_decay", 0.75))
        max_per_class = _cap_from(config)

        print(
            f"[client:{self.dataset_name}] round {rnd} "
            f"lr={lr} wd={weight_decay} epochs={epochs} bs={batch_size}"
        )

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self._log_gpu(f"round {rnd} fit-start")

        trainloader, _, num_examples = self._loaders(batch_size, max_per_class,
                                                     _val_cap_from(config))
        try:
            train(
                self.model,
                trainloader,
                epochs=epochs,
                device=self.device,
                lr=lr,
                weight_decay=weight_decay,
                backbone=self.backbone,
                finetune=self.finetune,
                layer_decay=layer_decay,
            )
        finally:
            self._release()

        try:
            with torch.no_grad():
                loss_tr, acc_tr, y_true, y_score = evaluate(
                    self.model, trainloader, device=self.device
                )
        finally:
            self._release()

        auc_tr = safe_auc(y_true, y_score)
        auc_tr_clean = float(auc_tr) if auc_tr == auc_tr else 0.0

        print(
            f"[client:{self.dataset_name}] train  loss={loss_tr:.4f} "
            f"acc={acc_tr:.4f} auc={auc_tr_clean:.4f}"
        )
        self._log_gpu(f"round {rnd} fit-end")

        if rnd > 0:
            self.writer.add_scalar("Train/Loss", loss_tr, rnd)
            self.writer.add_scalar("Train/Accuracy", acc_tr, rnd)
            self.writer.add_scalar("Train/AUC", auc_tr_clean, rnd)
            self.writer.flush()

        params = self.get_parameters()
        del y_true, y_score
        self._release()

        metrics = {
            "accuracy": float(acc_tr),
            "loss": float(loss_tr),
            "auc": auc_tr_clean,
        }
        return params, num_examples["trainset"], metrics

    def evaluate(self, rnd, config):
        batch_size = int(config.get("batch_size", 4))
        _, testloader, num_examples = self._loaders(batch_size, _cap_from(config),
                                                    _val_cap_from(config))

        self._log_gpu(f"round {rnd} eval-start")

        try:
            with torch.no_grad():
                loss, acc, y_true, y_score = evaluate(
                    self.model, testloader, device=self.device
                )
        finally:
            self._release()

        auc = safe_auc(y_true, y_score)
        auc_clean = float(auc) if auc == auc else 0.0

        print(
            f"[client:{self.dataset_name}] round {rnd} val  loss={loss:.4f} "
            f"acc={acc:.4f} auc={auc_clean:.4f}"
        )
        self._log_gpu(f"round {rnd} eval-end")

        if rnd > 0:
            self.writer.add_scalar("Validation/Loss", loss, rnd)
            self.writer.add_scalar("Validation/Accuracy", acc, rnd)
            self.writer.add_scalar("Validation/AUC", auc_clean, rnd)
            self.writer.flush()

        del y_true, y_score
        self._release()

        metrics = {
            "accuracy": float(acc),
            "loss": float(loss),
            "auc": auc_clean,
        }
        return float(loss), num_examples["testset"], metrics


# ---------------------------------------------------------------- flower handlers

def _node(context):
    """Site settings from the SuperNode's --node-config (run_supernode.py)."""
    nc = context.node_config

    def opt(key):
        v = nc.get(key, "")
        return str(v) if v not in (None, "") else None

    return {
        "site": str(nc["site"]),
        "token": str(nc.get("token", "")),
        "data_path": opt("data-path"),
        "cache_path": opt("cache-path"),
        "weights_path": opt("weights-path"),
        "save_path": opt("save-path"),
        "trial_tag": str(nc.get("trial-tag", "unknown")),
        "gpu_index": int(nc.get("gpu-index", 0)),
        "out_root": str(nc.get("out-root", "runs/fl_clients")),
        "finish_file": opt("finish-file"),
    }


def _handler(phase):
    """Wrap a handler: log timing, persist any failure to failure.log, re-raise
    so Flower returns it to the server as an error reply."""
    def deco(fn):
        @wraps(fn)
        def inner(msg: Message, context: Context) -> Message:
            node = _node(context)
            cfg = msg.content["config"] if "config" in msg.content else {}
            rnd = int(cfg.get("server_round", 0)) if hasattr(cfg, "get") else 0
            t0 = time.time()
            print(f"[client:{node['site']}] {phase} message received "
                  f"(round {rnd}, ClientApp pid {os.getpid()})", flush=True)
            try:
                reply = fn(msg, context, node)
            except BaseException as exc:
                write_failure(node["out_root"], node["site"], node["trial_tag"],
                              phase, rnd, exc)
                raise
            print(f"[client:{node['site']}] {phase} done in {time.time() - t0:.1f}s, "
                  f"sending reply", flush=True)
            return reply
        return inner
    return deco


def _client(node, spec, check_fingerprint=False):
    device = _pick_device(node["site"], node["gpu_index"])
    client = OCTClient(node["site"], node["data_path"], node["trial_tag"], device,
                       cache_path=node["cache_path"], out_root=node["out_root"])
    client.configure_model(
        spec,
        weights_path=node["weights_path"] if check_fingerprint else None,
        check_fingerprint=check_fingerprint,
    )
    return client


@app.query("join")
@_handler("join")
def join(msg: Message, context: Context, node) -> Message:
    cfg = msg.content["config"]
    spec = _spec_from(cfg)
    client = _client(node, spec, check_fingerprint=True)
    counts = client.train_class_counts()
    val_counts = client.val_class_counts()
    print(f"[client:{node['site']}] joining with train counts {counts}, "
          f"val counts {val_counts}", flush=True)

    import timm
    import flwr
    gpu = (torch.cuda.get_device_name(client.device)
           if client.device.type == "cuda" else "cpu")
    reply = ConfigRecord({
        "site": node["site"],
        "token": node["token"],
        "train_class_counts": json.dumps(counts),
        "val_class_counts": json.dumps(val_counts),
        "host": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "timm": timm.__version__,
        "numpy": np.__version__,
        "flwr": flwr.__version__,
        "device": gpu,
    })
    hint = os.environ.get("FL_TRANSFER_HINT")
    if hint:  # model size, so the SuperNode can show % for the first download
        try:
            Path(hint).write_text(str(sum(
                v.numel() * v.element_size() for v in client.model.state_dict().values())))
        except OSError:
            pass
    client.close()
    return Message(RecordDict({"config": reply}), reply_to=msg)


@app.query("echo")
@_handler("debug echo")
def echo(msg: Message, context: Context, node) -> Message:
    """Debug round trip. The payload arrives XOR-masked with a per-trip byte so
    no chunk can be served from a cache; unmask, verify, re-mask with the uplink
    byte and send it all back."""
    t_start = time.time()
    cfg = msg.content["config"]
    trip, trips = int(cfg["trip"]), int(cfg["trips"])
    params = xor_params(from_record(msg.content["arrays"]), int(cfg["key-down"]))
    got = digest(params)
    ok = got == str(cfg["sha256"])
    mb = nbytes(params) / 1024**2
    print(f"[client:{node['site']}] debug trip {trip}/{trips}: received "
          f"{mb:.0f} MB, sha256 {'OK' if ok else 'MISMATCH ' + got}", flush=True)
    back = to_record(xor_params(params, int(cfg["key-up"])))
    del params
    reply = ConfigRecord({
        "site": node["site"],
        "sha256": got,
        "match": ok,
        "received-at": t_start,
        "handler-s": time.time() - t_start,
    })
    return Message(RecordDict({"arrays": back, "config": reply}), reply_to=msg)


@app.train()
@_handler("train")
def fit(msg: Message, context: Context, node) -> Message:
    cfg = msg.content["config"]
    rnd = int(cfg["server_round"])
    client = _client(node, _spec_from(cfg))
    try:
        client.set_parameters(msg.content["arrays"])
        params, n, metrics = client.fit(rnd, cfg)
    finally:
        client.close()
    content = RecordDict({
        "arrays": to_record(params),
        "metrics": MetricRecord({"num-examples": int(n), **metrics}),
    })
    del params
    return Message(content, reply_to=msg)


@app.evaluate()
@_handler("evaluate")
def evaluate_fn(msg: Message, context: Context, node) -> Message:
    cfg = msg.content["config"]
    rnd = int(cfg["server_round"])
    client = _client(node, _spec_from(cfg))
    try:
        client.set_parameters(msg.content["arrays"])
        loss, n, metrics = client.evaluate(rnd, cfg)
        if bool(cfg.get("last_round", False)):
            # Never let a bad save path turn a finished run into a failure —
            # the server holds the authoritative copy of the same weights.
            try:
                saved = client.save_final(rnd, path=node["save_path"])
                print(f"[client:{node['site']}] final global weights (round "
                      f"{rnd}) saved to {saved.resolve()}", flush=True)
            except Exception as e:
                print(f"[client:{node['site']}] could not save final weights: "
                      f"{e}", file=sys.stderr, flush=True)
    finally:
        client.close()
    content = RecordDict({
        "metrics": MetricRecord({"num-examples": int(n), "loss": float(loss),
                                 "accuracy": metrics["accuracy"],
                                 "auc": metrics["auc"]}),
    })
    return Message(content, reply_to=msg)


@app.query("finish")
def finish(msg: Message, context: Context) -> Message:
    node = _node(context)
    cfg = msg.content["config"]
    status, reason = str(cfg.get("status", "done")), str(cfg.get("reason", ""))
    print(f"[client:{node['site']}] server says the run is {status.upper()}"
          + (f": {reason}" if reason else ""), flush=True)
    if node["finish_file"]:
        Path(node["finish_file"]).write_text(json.dumps(
            {"status": status, "reason": reason, "at": now_iso()}))
    return Message(RecordDict({"config": ConfigRecord({"ok": True})}), reply_to=msg)


def xor_params(params, key):
    """XOR every byte of every tensor with `key` (0-255). Self-inverse."""
    out = OrderedDict()
    for k, v in params.items():
        a = np.asarray(v)
        a = np.ascontiguousarray(a).reshape(a.shape)
        out[k] = (a.reshape(-1).view(np.uint8) ^ np.uint8(key)) \
            .view(a.dtype).reshape(a.shape)
    return out
