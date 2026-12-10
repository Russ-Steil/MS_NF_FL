#!/usr/bin/env python3
"""
DeLong tests comparing the AUCs of two models scored on the same test set.

Inputs are inference.py output folders. Each holds predictions.csv (one row per
B-scan) and patient_predictions.csv (one row per patient, mean-pooled). For
every comparison this script:

    1. pairs the two models' rows (same B-scan / same patient) and checks the
       two folders cover exactly the same cases with the same labels
    2. computes both AUCs with DeLong 95% CIs, the AUC difference with its 95%
       CI, z and the two-sided p-value, using DeLong's test for correlated ROC
       curves (DeLong, DeLong & Clarke-Pearson 1988), via the fast midrank
       algorithm of Sun & Xu (2014)
    3. does this at patient level (primary) and image level (secondary; DeLong
       assumes independent cases, and B-scans of one patient are not)

p-values are Holm-adjusted across all comparisons of a run, separately per
level. Per-image scores never leave a site, so each site runs this on its own
test set; the --combine mode then re-applies Holm across the sites' result
CSVs, which hold only aggregate numbers and can be shared.

Usage — one site, any number of comparisons (label, model A dir, model B dir):

    uv run --frozen python delong_test.py --test-site "CU Anschutz" \\
        --compare "RETFound: federated vs CU Anschutz only" \\
                  runs/inference/fed_retfound_ucd  runs/local/ucd/local_ucd_retfound/inference_test \\
        --compare "RETFound: federated vs UniPD only" \\
                  runs/inference/fed_retfound_ucd  runs/inference/unipd_local_retfound_on_ucd \\
        --out-dir runs/delong/ucd

Usage — combine the per-site results into one family for the Holm correction:

    uv run --frozen python delong_test.py --combine \\
        runs/delong/ucd/delong_results.csv runs/delong/unipd/delong_results.csv \\
        --out-dir runs/delong/combined

Outputs, in --out-dir: delong_results.txt (readable) and delong_results.csv.
"""
import argparse
import csv
import math
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

LEVELS = (  # (name, file, key column) — patient first: it is the primary analysis
    ("patient", "patient_predictions.csv", "patient_id"),
    ("image", "predictions.csv", "filepath"),
)
Z95 = norm.ppf(0.975)
FIELDS = ["test_site", "comparison", "level", "model_a", "model_b", "n", "n_ms", "n_control",
          "auc_a", "auc_a_ci_low", "auc_a_ci_high", "auc_b", "auc_b_ci_low", "auc_b_ci_high",
          "auc_diff", "diff_ci_low", "diff_ci_high", "z", "p", "p_holm"]


# ---------------------------------------------------------------------------
# DeLong (fast midrank implementation, Sun & Xu 2014)
# ---------------------------------------------------------------------------

def midrank(x):
    """Midranks (1-based, ties averaged) of a 1-D array."""
    order = np.argsort(x, kind="mergesort")
    z = x[order]
    n = len(x)
    t = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=float)
    out[order] = t
    return out


def delong_auc_cov(y_true, scores):
    """AUCs of k score vectors on the same cases and their DeLong covariance.

    y_true: (n,) 0/1 labels, 1 = MS. scores: (k, n).
    """
    y = np.asarray(y_true).astype(int)
    pos = scores[:, y == 1]
    neg = scores[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    if m < 2 or n < 2:
        raise ValueError(f"need at least 2 cases per class, got MS={m}, control={n}")
    tx = np.stack([midrank(r) for r in pos])
    ty = np.stack([midrank(r) for r in neg])
    tz = np.stack([midrank(r) for r in np.concatenate([pos, neg], axis=1)])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n            # structural components, positives
    v10 = 1.0 - (tz[:, m:] - ty) / m      # structural components, negatives
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def delong_compare(y_true, score_a, score_b):
    aucs, cov = delong_auc_cov(y_true, np.vstack([score_a, score_b]))
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    se = math.sqrt(var) if var > 0 else 0.0
    if se > 0:
        z = diff / se
        p = float(2.0 * norm.sf(abs(z)))
    else:   # identical score rankings
        z, p = 0.0, 1.0

    def ci(a, v):
        h = Z95 * math.sqrt(max(v, 0.0))
        return max(0.0, a - h), min(1.0, a + h)

    return {
        "auc_a": float(aucs[0]), "auc_b": float(aucs[1]),
        "ci_a": ci(aucs[0], cov[0, 0]), "ci_b": ci(aucs[1], cov[1, 1]),
        "auc_diff": diff, "diff_ci": (diff - Z95 * se, diff + Z95 * se),
        "z": float(z), "p": p,
    }


def holm(pvals):
    """Holm step-down adjusted p-values; NaNs are left out and stay NaN."""
    p = np.asarray(pvals, dtype=float)
    adj = np.full_like(p, np.nan)
    ok = np.where(np.isfinite(p))[0]
    order = ok[np.argsort(p[ok])]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# ---------------------------------------------------------------------------
# Reading and pairing inference.py output
# ---------------------------------------------------------------------------

def read_predictions(folder, fname, key_col):
    path = Path(folder) / fname
    if not path.is_file():
        raise SystemExit(f"missing {path} — is {folder} an inference.py output folder?")
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = r[key_col]
            if key_col == "filepath":
                # class folder + filename: robust to the two runs having been
                # given different (e.g. symlinked) data roots for the same images
                p = Path(key)
                key = f"{p.parent.name}/{p.name}"
            if key in rows:
                raise SystemExit(f"duplicate case {key!r} in {path}")
            rows[key] = (int(r["label"]), float(r["p_ms"]))
    return rows


def paired_arrays(dir_a, dir_b, fname, key_col):
    a = read_predictions(dir_a, fname, key_col)
    b = read_predictions(dir_b, fname, key_col)
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a or only_b:
        raise SystemExit(
            f"{fname}: the two folders do not cover the same cases "
            f"({len(only_a)} only in A, e.g. {only_a[:3]}; "
            f"{len(only_b)} only in B, e.g. {only_b[:3]}). "
            f"DeLong needs both models scored on the same test set.")
    keys = sorted(a)
    bad = [k for k in keys if a[k][0] != b[k][0]]
    if bad:
        raise SystemExit(f"{fname}: labels disagree for {len(bad)} cases, e.g. {bad[:3]}")
    y = np.array([a[k][0] for k in keys], dtype=int)
    sa = np.array([a[k][1] for k in keys], dtype=float)
    sb = np.array([b[k][1] for k in keys], dtype=float)
    return y, sa, sb


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def f3(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def fp(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def write_outputs(rows, out_dir, header_lines):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "delong_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in FIELDS})

    lines = list(header_lines)
    for level, _, _ in LEVELS:
        sub = [r for r in rows if r["level"] == level]
        if not sub:
            continue
        tag = "PRIMARY" if level == "patient" else "SECONDARY (cases not independent)"
        lines += ["", f"{level.upper()} LEVEL — {tag}", "-" * 78]
        for r in sub:
            lines += [
                f"{r['test_site']} | {r['comparison']}",
                f"  A  {r['model_a']}",
                f"  B  {r['model_b']}",
                f"  n = {r['n']} (MS {r['n_ms']}, control {r['n_control']})",
                f"  AUC A  {f3(r['auc_a'])}  [95% CI {f3(r['auc_a_ci_low'])}–{f3(r['auc_a_ci_high'])}]",
                f"  AUC B  {f3(r['auc_b'])}  [95% CI {f3(r['auc_b_ci_low'])}–{f3(r['auc_b_ci_high'])}]",
                f"  A − B  {r['auc_diff']:+.3f}  [95% CI {r['diff_ci_low']:+.3f} to {r['diff_ci_high']:+.3f}]",
                f"  z = {r['z']:.3f}   p = {fp(r['p'])}   p (Holm) = {fp(r['p_holm'])}",
                "",
            ]
    txt = "\n".join(lines) + "\n"
    (out_dir / "delong_results.txt").write_text(txt)
    print(txt)
    print(f"[delong] wrote {out_dir / 'delong_results.txt'} and delong_results.csv")


def apply_holm(rows):
    for level, _, _ in LEVELS:
        idx = [i for i, r in enumerate(rows) if r["level"] == level]
        adj = holm([rows[i]["p"] for i in idx])
        for i, a in zip(idx, adj):
            rows[i]["p_holm"] = float(a)
    return rows


# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="DeLong tests between inference.py outputs")
    p.add_argument("--compare", nargs=3, action="append", metavar=("LABEL", "DIR_A", "DIR_B"),
                   help="a comparison: label, model A's inference folder, model B's "
                        "inference folder (both scored on the same test set); repeatable")
    p.add_argument("--test-site", default="",
                   help="name of the test set the folders were scored on, for the report")
    p.add_argument("--combine", nargs="+", metavar="CSV",
                   help="instead of computing, merge delong_results.csv files from "
                        "several sites and re-apply Holm across all of them")
    p.add_argument("--out-dir", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if args.combine:
        if args.compare:
            raise SystemExit("use either --compare or --combine, not both")
        rows = []
        for path in args.combine:
            with open(path, newline="") as f:
                for r in csv.DictReader(f):
                    for k in FIELDS:
                        if k not in ("test_site", "comparison", "level", "model_a", "model_b"):
                            r[k] = float(r[k]) if r[k] not in ("", "nan") else float("nan")
                    for k in ("n", "n_ms", "n_control"):
                        r[k] = int(r[k])
                    rows.append(r)
        rows = apply_holm(rows)
        n_pat = sum(r["level"] == "patient" for r in rows)
        write_outputs(rows, args.out_dir, [
            "DeLong tests — combined across sites",
            "=" * 78,
            f"Generated  {now}",
            f"Sources    {', '.join(args.combine)}",
            f"Holm correction across all {n_pat} patient-level comparisons, and "
            f"separately across the image-level ones.",
        ])
        return

    if not args.compare:
        raise SystemExit("give at least one --compare LABEL DIR_A DIR_B (or --combine)")

    rows = []
    for label, dir_a, dir_b in args.compare:
        for level, fname, key_col in LEVELS:
            y, sa, sb = paired_arrays(dir_a, dir_b, fname, key_col)
            res = delong_compare(y, sa, sb)
            # Cross-check the DeLong AUCs against sklearn; they must agree.
            for name, s, a in (("A", sa, res["auc_a"]), ("B", sb, res["auc_b"])):
                ref = roc_auc_score(y, s)
                if abs(ref - a) > 1e-9:
                    raise SystemExit(f"{label} {level} {name}: DeLong AUC {a} != sklearn {ref}")
            rows.append({
                "test_site": args.test_site, "comparison": label, "level": level,
                "model_a": os.path.abspath(dir_a), "model_b": os.path.abspath(dir_b),
                "n": int(len(y)), "n_ms": int(y.sum()), "n_control": int((y == 0).sum()),
                "auc_a": res["auc_a"], "auc_a_ci_low": res["ci_a"][0], "auc_a_ci_high": res["ci_a"][1],
                "auc_b": res["auc_b"], "auc_b_ci_low": res["ci_b"][0], "auc_b_ci_high": res["ci_b"][1],
                "auc_diff": res["auc_diff"], "diff_ci_low": res["diff_ci"][0],
                "diff_ci_high": res["diff_ci"][1], "z": res["z"], "p": res["p"],
            })

    rows = apply_holm(rows)
    write_outputs(rows, args.out_dir, [
        f"DeLong tests — {args.test_site or 'test set'}",
        "=" * 78,
        f"Generated  {now}",
        f"Holm correction across the {len(args.compare)} comparison(s) of this run, "
        f"per level. To correct across both sites, run --combine on both sites' CSVs.",
        "Patient level: mean p(MS) per patient. Image level: one row per B-scan.",
    ])


if __name__ == "__main__":
    main()