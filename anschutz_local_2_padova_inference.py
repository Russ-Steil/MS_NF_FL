#!/usr/bin/env python3
"""
Score the CU Anschutz-only local models on the UniPD test set, at UniPD.

Runs the repo's own inference.py once per checkpoint (ResNet50 and RETFound),
so the numbers are computed by exactly the code that scores every other model
in the paper, then collects both runs into one summary .txt.

The images never leave UniPD: the checkpoints come to the data, inference runs
here, and only the summary (aggregate metrics) needs to be sent back.

Each checkpoint carries its own backbone and input size, so no --backbone is
needed. UniPD images get the same 500-px crop as in training (inference.py
applies it for --site unipd), and the test split is decoded from the PNGs
under <data-path>/test (cache_images.py only caches train and val).

Run from the folder that holds inference.py and the repo's uv environment
(e.g. the MS_NF_FL checkout on the flwr branch):

    uv run --frozen python anschutz_local_2_padova_inference.py \\
        --data-path /path/to/unipd/data \\
        --resnet-checkpoint /path/to/local_ucd_resnet/model_best_val_auc.pth \\
        --retfound-checkpoint /path/to/local_ucd_retfound/model_best_val_auc.pth \\
        --out-dir runs/anschutz_local_2_padova

Outputs, in --out-dir:
    resnet/      full inference.py output for the ResNet50 checkpoint
    retfound/    full inference.py output for the RETFound checkpoint
                 (each has metrics.json, metrics.txt, metrics_patient.txt,
                 predictions.csv, patient_predictions.csv, ROC and confusion
                 plots)
    anschutz_local_2_padova_results.txt   both models, image and patient level

predictions.csv / patient_predictions.csv are the inputs to delong_test.py.
They hold per-image and per-patient scores, so they stay at UniPD; run the
DeLong comparisons on the UniPD test set here.
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = (("resnet", "ResNet50", "resnet_checkpoint"),
          ("retfound", "RETFound", "retfound_checkpoint"))
THRESHOLD = 0.5


def parse_args():
    p = argparse.ArgumentParser(
        description="CU Anschutz-only checkpoints scored on the UniPD test set")
    p.add_argument("--data-path", required=True,
                   help="UniPD ImageFolder root with test/<class>/ (and val/<class>/)")
    p.add_argument("--resnet-checkpoint", required=True,
                   help="CU Anschutz-only ResNet50 model_best_val_auc.pth")
    p.add_argument("--retfound-checkpoint", required=True,
                   help="CU Anschutz-only RETFound model_best_val_auc.pth")
    p.add_argument("--out-dir", default="runs/anschutz_local_2_padova")
    p.add_argument("--labels-csv", default=None,
                   help="CSV with ages for the age analysis; defaults to "
                        "<data-path>/labels.csv if it exists")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--gpu-index", type=int, default=0)
    return p.parse_args()


def run_inference(ckpt, out_dir, args):
    cmd = [
        sys.executable, str(HERE / "inference.py"),
        "--checkpoint", str(ckpt),
        "--data-path", args.data_path,
        "--site", "unipd",
        "--split", "test",
        "--val-split", "none",          # skip the entropy analysis
        "--threshold", str(THRESHOLD),
        "--batch-size", str(args.batch_size),
        "--out-dir", str(out_dir),
        "--gpu-index", str(args.gpu_index),
    ]
    if args.labels_csv:
        cmd += ["--labels-csv", args.labels_csv]
    print(f"\n[anschutz->padova] {' '.join(cmd)}\n", flush=True)
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise SystemExit(f"inference.py failed for {ckpt} (exit {result.returncode})")
    with open(out_dir / "metrics.json") as f:
        return json.load(f)


def fmt(x, nd=3):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "n/a"
    return "n/a" if x != x else f"{x:.{nd}f}"


def level_block(stats, age, unit):
    lines = [
        f"  N ({unit}s)               {stats['n']}  "
        f"(MS={stats['n_pos']}, Control={stats['n_neg']})",
        f"  AUC                     {fmt(stats['auc'])}",
        f"  Balanced accuracy       {fmt(stats['balanced_accuracy'])}",
        f"  Sensitivity             {fmt(stats['sensitivity_recall'])}",
        f"  Specificity             {fmt(stats['specificity'])}",
        f"  PPV                     {fmt(stats['precision_ppv'])}",
        f"  F1                      {fmt(stats['f1'])}",
        f"  Cohen's kappa           {fmt(stats['kappa'])}",
        f"  Accuracy                {fmt(stats['accuracy'])}",
        f"  TP={stats['tp']}  FP={stats['fp']}  FN={stats['fn']}  TN={stats['tn']}",
    ]
    if age and age.get("n_with_age", 0) >= 3:
        lines += [
            f"  AUC of age alone        {fmt(age['age_auc'])}",
            f"  Spearman rho (age, p)   {fmt(age['spearman_rho'])}  "
            f"(p = {age['spearman_p']:.3g}, n = {age['n_with_age']})",
        ]
    return lines


def main():
    args = parse_args()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    ckpts = {key: Path(getattr(args, attr)) for key, _, attr in MODELS}
    for key, ck in ckpts.items():
        if not ck.is_file():
            raise SystemExit(f"--{key}-checkpoint does not exist: {ck}")
    if not (Path(args.data_path) / "test").is_dir():
        raise SystemExit(f"no test/ split under --data-path {args.data_path}")

    results = {}
    for key, name, _ in MODELS:
        results[key] = run_inference(ckpts[key], out_root / key, args)

    t = f"{THRESHOLD:g}"
    lines = [
        "CU Anschutz-only models on the UniPD test set",
        "=" * 64,
        f"Generated   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Data        {args.data_path} (split: test, UniPD crop applied)",
        f"Threshold   {t} (threshold-dependent metrics)",
        "Patient     mean p(MS) over each patient's B-scans",
        "",
    ]
    for key, name, _ in MODELS:
        m = results[key]
        lines += [
            "-" * 64,
            f"{name}  (training data: CU Anschutz only)",
            f"Checkpoint  {m['checkpoint']}",
            "-" * 64,
            "Image level",
            *level_block(m[f"stats_at_{t}"], m.get("age_stats"), "image"),
            "",
            "Patient level",
            *level_block(m[f"patient_stats_at_{t}"], m.get("patient_age_stats"), "patient"),
            "",
        ]

    # Compact rows in the order of the paper's Table 3 (UniPD block).
    lines += ["=" * 64,
              "Table 3 rows (UniPD test set, training data: CU Anschutz)",
              "Backbone  Level    AUC    BAcc   Sens   Spec   PPV    F1     kappa"]
    for key, name, _ in MODELS[::-1]:          # RETFound first, as in Table 3
        m = results[key]
        for level, sk in (("Image", f"stats_at_{t}"), ("Patient", f"patient_stats_at_{t}")):
            s = m[sk]
            lines.append(
                f"{name:<9} {level:<8} {fmt(s['auc']):<6} {fmt(s['balanced_accuracy']):<6} "
                f"{fmt(s['sensitivity_recall']):<6} {fmt(s['specificity']):<6} "
                f"{fmt(s['precision_ppv']):<6} {fmt(s['f1']):<6} {fmt(s['kappa'])}")

    txt = "\n".join(lines) + "\n"
    out_txt = out_root / "anschutz_local_2_padova_results.txt"
    out_txt.write_text(txt)
    print("\n" + txt)
    print(f"[anschutz->padova] results written to {out_txt}")


if __name__ == "__main__":
    main()