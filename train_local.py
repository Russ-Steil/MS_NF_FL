#!/usr/bin/env python3
"""
Single-site (local) training that runs the federated pipeline's own code.

The goal is that a local model and the federated model differ as little as
possible, so the local-vs-federated comparison measures federation. This
script does not reimplement the pipeline; it imports the same pieces the
Flower ClientApp uses:

    data      fl_client.build_datasets / build_loaders   (same images, cache,
              crop, resize, augmentation, ImageNet normalization, balanced
              per-epoch draw)
    model     model.build_model                           (same backbone, head,
              RETFound remap + pos-embed interpolation, 224x448 input)
    optimizer train.build_optimizer                       (SGD for resnet,
              AdamW + layer decay for retfound)
    metrics   train.evaluate / train.safe_auc             (same val AUC)

Training is a plain epoch loop rather than federated rounds:

    build the optimizer ONCE (its state carries across every epoch)
    for each epoch, up to --epochs:
        one pass over a fresh balanced draw of the training set
        evaluate on the whole val split
        during the first --warmup-epochs: LR ramps linearly from 0.1x to 1x,
            and the epoch is neither eligible as the best checkpoint nor
            counted toward early stopping
        after warm-up: constant LR; keep the checkpoint if val AUC is the
            best so far; stop if it has not improved for --patience epochs
    score the best checkpoint on the test split with inference.py

The optimizer is built once here on purpose. train.train() builds a new
optimizer every time it is called (that is how each FL round starts fresh), so
calling it one epoch at a time would wipe AdamW / momentum state every epoch.
The per-batch step below is the same as train.train()'s.

Class balancing: with no server there is no cross-site cap, so each epoch draws
the site's own minority count per class (redrawn every epoch) — the same
fallback a federated client uses when it runs uncapped — and validation uses
the whole val split.

Run it from the folder holding this file, the repo modules it imports, and the
repo's pyproject.toml + uv.lock (it imports fl_client, which needs flwr):

    uv run --frozen python train_local.py --site ucd \\
        --data-path /path/to/data \\
        --cache-path /path/to/cache/ucd_512 \\
        --backbone retfound \\
        --retfound-weights /data/russ/weights/retfound_oct.safetensors \\
        --trial-tag local_ucd_retfound --gpu-index 0

Outputs, in <out-root>/<site>/<trial-tag>/:
    model_best_val_auc.pth   best post-warm-up epoch by val AUC
    inference_test/          inference.py output for that checkpoint on the
                             test split (metrics.json, patient-level metrics,
                             ROC, confusion matrices, age and entropy analysis)
    model_final.pth          last epoch run
    metrics.csv              per-epoch train/val loss, accuracy, AUC
    curves.png               train/val loss and AUC per epoch, warm-up shaded,
                             best epoch marked; rewritten after every epoch
    config.json              the run's settings
    summary.json             best epoch, val AUC, why training stopped
    TensorBoard scalars      same tags as the federated client, per epoch

Both checkpoints are saved in the same wrapped format as the federated client's
per-site copy (state_dict + backbone + input_hw). The test step runs
inference.py itself, in a separate process, so the local models are scored by
exactly the code that scores the federated checkpoints. It decodes the test
PNGs from --data-path (cache_images.py does not cache the test split).
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fl_client import build_datasets, build_loaders
from model import BACKBONES, RETFOUND_INPUT_HW, build_model
from my_datasets import (get_cached_train_transform, get_cached_val_transform,
                         get_train_transform, get_val_transform)
from train import build_optimizer, evaluate, safe_auc

SITES = ("ucd", "unipd")


def parse_args():
    # Optimizer defaults are the federated run-config defaults in pyproject.toml
    # [tool.flwr.app.config]. Change them here only together with the FL run.
    p = argparse.ArgumentParser(description="Local (single-site) training with the FL pipeline")
    p.add_argument("--site", required=True, choices=SITES,
                   help="decides the UniPD crop, exactly as in the FL client")
    p.add_argument("--data-path", required=True,
                   help="ImageFolder root (<data-path>/train/<class>, <data-path>/val/<class>)")
    p.add_argument("--cache-path", default=None,
                   help="cache built by cache_images.py; omit to decode images on the fly")
    p.add_argument("--backbone", default="retfound", choices=list(BACKBONES))
    p.add_argument("--retfound-weights", default="",
                   help="RETFound checkpoint; required when --backbone retfound")
    p.add_argument("--epochs", type=int, default=50,
                   help="maximum number of epochs")
    p.add_argument("--patience", type=int, default=15,
                   help="stop after this many post-warm-up epochs without a new best val AUC")
    p.add_argument("--warmup-epochs", type=int, default=5,
                   help="linear LR warm-up from 0.1x to 1x over this many epochs; these "
                        "epochs are not eligible as the best checkpoint and do not "
                        "count toward early stopping (0 disables)")
    p.add_argument("--batch-size", type=int, default=4)
    # resnet: SGD + momentum
    p.add_argument("--lr", type=float, default=0.0005)
    p.add_argument("--weight-decay", type=float, default=0.0001)
    # retfound: AdamW + layer-wise LR decay
    p.add_argument("--retfound-lr", type=float, default=0.001)
    p.add_argument("--retfound-weight-decay", type=float, default=0.05)
    p.add_argument("--retfound-layer-decay", type=float, default=0.75)
    p.add_argument("--trial-tag", required=True)
    p.add_argument("--out-root", default="runs/local")
    p.add_argument("--gpu-index", type=int, default=0)
    return p.parse_args()


def set_input_hw(train_ds, val_ds, site, cache_path, input_hw):
    """RETFound's second resize to 224x448, as OCTClient._set_input_hw does it."""
    crop = site == "unipd"
    if cache_path:
        train_ds.transform = get_cached_train_transform(input_hw)
        val_ds.transform = get_cached_val_transform(input_hw)
    else:
        train_ds.transform = get_train_transform(crop_img=crop, input_hw=input_hw)
        val_ds.transform = get_val_transform(crop_img=crop, input_hw=input_hw)
    print(f"[local:{site}] model input {input_hw[0]}x{input_hw[1]}")


def save_checkpoint(model, path, backbone, input_hw, epoch, site, trial_tag, val_auc):
    """Same wrapped layout as OCTClient.save_final, so inference.py loads it as-is."""
    state_dict = OrderedDict(
        (k, v.detach().to("cpu", copy=True)) for k, v in model.state_dict().items()
    )
    torch.save({
        "state_dict": state_dict,
        "backbone": backbone,
        "input_hw": list(input_hw) if input_hw else None,
        "round": int(epoch),          # inference.py reads this key; here it is the epoch
        "epoch": int(epoch),
        "site": site,
        "trial_tag": trial_tag,
        "training": "local",
        "val_auc": float(val_auc),
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }, path)
    del state_dict


def train_one_epoch(model, loader, optimizer, criterion, device, desc):
    """train.train()'s per-batch step, for one epoch, with running train metrics.

    Train metrics come from the training pass itself (train mode, augmented
    batches) rather than a second pass, so they cost nothing extra.
    """
    model.train()
    loss_sum, n_batches, correct, total = 0.0, 0, 0, 0
    scores, labels_all = [], []
    for images, labels in tqdm(loader, desc=desc, total=len(loader)):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item()
        n_batches += 1
        with torch.no_grad():
            scores.append(torch.softmax(outputs, dim=1)[:, 1].detach().cpu().numpy())
            labels_all.append(labels.cpu().numpy())
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    y_score = np.concatenate(scores) if scores else np.array([], dtype=np.float32)
    y_true = np.concatenate(labels_all) if labels_all else np.array([], dtype=np.int64)
    loss = loss_sum / n_batches if n_batches else 0.0
    acc = correct / total if total else 0.0
    return float(loss), float(acc), y_true.astype(np.uint8), y_score.astype(np.float32)


def save_curves(history, path, best_epoch, warmup_epochs, title):
    """Train/val loss and AUC per epoch. Written to a temp file and swapped in,
    so the PNG can be opened mid-run without ever catching a half-written file."""
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, key, name in ((axes[0], "loss", "Cross-entropy loss"), (axes[1], "auc", "AUC")):
        ax.plot(ep, [h[f"train_{key}"] for h in history], "-o", ms=3, label="Train")
        ax.plot(ep, [h[f"val_{key}"] for h in history], "-o", ms=3, label="Validation")
        n_warm = min(warmup_epochs, ep[-1])
        if n_warm > 0:
            ax.axvspan(0.5, n_warm + 0.5, color="gray", alpha=0.15, label="Warm-up")
        if best_epoch > 0:
            ax.axvline(best_epoch, color="tab:green", ls="--", lw=1,
                       label=f"Best (epoch {best_epoch})")
        ax.set_xlabel("Epoch")
        ax.set_title(name)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    axes[1].axhline(0.5, color="gray", ls=":", lw=1)
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    tmp = path.with_name(path.stem + ".tmp.png")
    fig.savefig(tmp, dpi=150)
    plt.close(fig)
    os.replace(tmp, path)


def release(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main():
    args = parse_args()

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu_index}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    retfound = args.backbone == "retfound"
    if retfound:
        if not args.retfound_weights:
            raise SystemExit("--backbone retfound requires --retfound-weights")
        if not os.path.isfile(args.retfound_weights):
            raise SystemExit(f"--retfound-weights does not exist: {args.retfound_weights}")
        lr, weight_decay = args.retfound_lr, args.retfound_weight_decay
    else:
        lr, weight_decay = args.lr, args.weight_decay
    layer_decay = args.retfound_layer_decay

    out_dir = Path(args.out_root) / args.site / args.trial_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data: the FL client's own construction --------------------------------
    train_ds, val_ds, num_workers = build_datasets(
        args.site, args.data_path, cache_path=args.cache_path
    )

    # ---- model: the FL factory -------------------------------------------------
    model, spec = build_model(
        args.backbone,
        weights_path=args.retfound_weights if retfound else None,
        finetune=True,
        input_hw=RETFOUND_INPUT_HW,
    )
    input_hw = tuple(spec["input_hw"]) if retfound else None
    if input_hw is not None:
        set_input_hw(train_ds, val_ds, args.site, args.cache_path, input_hw)
    model = model.to(device)

    # No cross-site caps: per-class draw = this site's minority count, whole val.
    trainloader, valloader, num_examples, sampler = build_loaders(
        train_ds, val_ds, num_workers, args.batch_size
    )
    train_counts = dict(zip(*[a.tolist() for a in np.unique(np.array(train_ds.targets), return_counts=True)]))
    print(f"[local:{args.site}] train classes {train_counts} -> "
          f"{sampler.per_class}/class = {len(sampler)} images per epoch (redrawn each epoch); "
          f"val {num_examples['testset']} images")

    # ---- optimizer: the FL recipe, built once ----------------------------------
    optimizer = build_optimizer(model, args.backbone, lr, weight_decay,
                                finetune=True, layer_decay=layer_decay)
    criterion = nn.CrossEntropyLoss()

    # Linear warm-up, stepped once per epoch, then constant (the FL recipe has
    # no schedule). LinearLR scales every param group by the same factor, so
    # RETFound's layer-decay ratios are preserved throughout.
    scheduler = None
    if args.warmup_epochs > 0:
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=args.warmup_epochs
        )

    config = {
        **vars(args),
        "effective_lr": lr,
        "effective_weight_decay": weight_decay,
        "input_hw": list(input_hw) if input_hw else None,
        "train_class_counts": {str(k): int(v) for k, v in train_counts.items()},
        "per_class_draw": int(sampler.per_class),
        "images_per_epoch": int(len(sampler)),
        "val_images": int(num_examples["testset"]),
        "class_to_idx": train_ds.class_to_idx,
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "torch": torch.__version__,
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    writer = SummaryWriter(log_dir=str(out_dir))
    csv_path = out_dir / "metrics.csv"
    fields = ["epoch", "lr_scale", "warmup", "train_loss", "train_acc", "train_auc",
              "val_loss", "val_acc", "val_auc", "epoch_seconds"]
    with open(csv_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()

    best_auc, best_epoch, since_best = -1.0, -1, 0
    stop_reason = f"reached max epochs ({args.epochs})"
    t_start = time.time()
    epoch = 0
    auc_v = 0.0

    history = []
    curves_path = out_dir / "curves.png"
    curves_title = (f"{args.site} local {args.backbone} — {args.trial_tag} "
                    f"(lr {lr:g}, bs {args.batch_size})")

    base_lrs = [g["lr"] for g in optimizer.param_groups]
    if scheduler is not None:
        base_lrs = list(scheduler.base_lrs)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        in_warmup = epoch <= args.warmup_epochs
        lr_scale = optimizer.param_groups[0]["lr"] / base_lrs[0] if base_lrs[0] else 1.0
        if in_warmup:
            print(f"[local:{args.site}] warm-up epoch {epoch}/{args.warmup_epochs} "
                  f"(LR x{lr_scale:.2f})", flush=True)
        try:
            loss_tr, acc_tr, yt, st = train_one_epoch(
                model, trainloader, optimizer, criterion, device,
                desc=f"Epoch {epoch}/{args.epochs}")
        finally:
            release(device)
        if scheduler is not None and epoch <= args.warmup_epochs:
            scheduler.step()

        with torch.no_grad():
            loss_v, acc_v, yv, sv = evaluate(model, valloader, device=device)
        release(device)

        # NaN AUC (one class only) becomes 0.0, as the FL client reports it.
        auc_tr = safe_auc(yt, st)
        auc_tr = float(auc_tr) if auc_tr == auc_tr else 0.0
        auc_v = safe_auc(yv, sv)
        auc_v = float(auc_v) if auc_v == auc_v else 0.0
        dur = time.time() - t0

        print(f"[local:{args.site}] epoch {epoch} train loss={loss_tr:.4f} acc={acc_tr:.4f} "
              f"auc={auc_tr:.4f} | val loss={loss_v:.4f} acc={acc_v:.4f} auc={auc_v:.4f} "
              f"[{dur / 60:.1f} min]", flush=True)

        writer.add_scalar("Train/Loss", loss_tr, epoch)
        writer.add_scalar("Train/Accuracy", acc_tr, epoch)
        writer.add_scalar("Train/AUC", auc_tr, epoch)
        writer.add_scalar("Validation/Loss", loss_v, epoch)
        writer.add_scalar("Validation/Accuracy", acc_v, epoch)
        writer.add_scalar("Validation/AUC", auc_v, epoch)
        writer.add_scalar("LR_scale", lr_scale, epoch)
        writer.flush()

        with open(csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow({
                "epoch": epoch, "lr_scale": round(lr_scale, 4), "warmup": int(in_warmup),
                "train_loss": loss_tr, "train_acc": acc_tr,
                "train_auc": auc_tr, "val_loss": loss_v, "val_acc": acc_v,
                "val_auc": auc_v, "epoch_seconds": round(dur, 1),
            })

        # Warm-up epochs are reported but never selected and never counted.
        # After that, same rule as the FL server: strictly better val AUC
        # replaces the best.
        if in_warmup:
            pass
        elif auc_v > best_auc:
            best_auc, best_epoch, since_best = auc_v, epoch, 0
            save_checkpoint(model, out_dir / "model_best_val_auc.pth", args.backbone,
                            input_hw, epoch, args.site, args.trial_tag, auc_v)
            print(f"[local:{args.site}] new best val AUC {auc_v:.4f} at epoch {epoch}", flush=True)
        else:
            since_best += 1
            print(f"[local:{args.site}] no improvement for {since_best}/{args.patience} epochs "
                  f"(best {best_auc:.4f} at epoch {best_epoch})", flush=True)

        del yt, st, yv, sv

        history.append({"epoch": epoch, "train_loss": loss_tr, "val_loss": loss_v,
                        "train_auc": auc_tr, "val_auc": auc_v})
        try:
            save_curves(history, curves_path, best_epoch, args.warmup_epochs, curves_title)
        except Exception as e:   # a plotting failure must never kill training
            print(f"[local:{args.site}] WARN could not write {curves_path}: {e}", flush=True)

        if since_best >= args.patience:
            stop_reason = (f"early stopping: no val AUC improvement for "
                           f"{args.patience} epochs")
            print(f"[local:{args.site}] {stop_reason}", flush=True)
            break

    save_checkpoint(model, out_dir / "model_final.pth", args.backbone, input_hw,
                    epoch, args.site, args.trial_tag, auc_v)
    writer.close()

    if best_epoch < 0:
        # Only possible when the run ended inside warm-up (--epochs <= --warmup-epochs).
        raise SystemExit(f"[local:{args.site}] no post-warm-up epoch was run, so there "
                         f"is no best checkpoint; raise --epochs above --warmup-epochs")

    # Free the GPU before inference.py loads its own copy of the model.
    del model, optimizer, scheduler, trainloader, valloader
    release(device)

    summary = {
        "best_epoch": best_epoch,
        "best_val_auc": best_auc,
        "epochs_run": epoch,
        "max_epochs": args.epochs,
        "patience": args.patience,
        "warmup_epochs": args.warmup_epochs,
        "stop_reason": stop_reason,
        "total_hours": round((time.time() - t_start) / 3600, 4),
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[local:{args.site}] training done — best val AUC {best_auc:.4f} at epoch "
          f"{best_epoch}; {stop_reason}")

    # ---- test: the same inference.py that scores the federated checkpoints ----
    test_dir = out_dir / "inference_test"
    cmd = [
        sys.executable, str(Path(__file__).resolve().parent / "inference.py"),
        "--checkpoint", str(out_dir / "model_best_val_auc.pth"),
        "--data-path", args.data_path,
        "--site", args.site,
        "--split", "test",
        "--val-split", "val",
        "--out-dir", str(test_dir),
        "--gpu-index", str(args.gpu_index),
    ]
    print(f"[local:{args.site}] scoring epoch {best_epoch} on test:\n  {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd)
    summary["test_inference_dir"] = str(test_dir)
    summary["test_inference_exit_code"] = result.returncode
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    if result.returncode != 0:
        raise SystemExit(f"[local:{args.site}] inference.py failed (exit {result.returncode}); "
                         f"the checkpoint is at {out_dir / 'model_best_val_auc.pth'}")
    print(f"[local:{args.site}] done — test results in {test_dir}")


if __name__ == "__main__":
    main()