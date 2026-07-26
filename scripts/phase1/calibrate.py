"""
Phase 1.2: Post-hoc calibration methods for VLM emotion predictions.

Reads predictions.csv, splits into calibration/test sets, applies:
1. Platt Scaling (affine: a*x + b per dimension)
2. Temperature Scaling (single T across all dims)
3. Isotonic Regression (non-parametric monotonic per dimension)

Evaluates: calibrated MAE, r preservation, cross-dataset generalization.

Usage:
    python scripts/phase1/calibrate.py \
        --pred_dirs results/phase1/laigai_zs results/phase1/iaps_zs results/phase1/naps_zs \
        --output_dir results/phase1/calibration
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression


def canonical_dim(dim_name: str) -> str:
    return {
        "motivated to approach": "approach",
        "motivated to avoid": "avoid",
        "emotional valence": "valence",
        "emotional arousal": "arousal",
    }.get(dim_name, dim_name)


def load_predictions(*pred_dirs: str) -> pd.DataFrame:
    parts = []
    for d in pred_dirs:
        p = Path(d) / "predictions.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
    return pd.concat(parts, ignore_index=True)


def platt_scaling(train_pred, train_gt, test_pred):
    """Affine calibration: a*x + b fitted on train, applied to test."""
    lr = LinearRegression()
    lr.fit(train_pred.reshape(-1, 1), train_gt)
    return lr.predict(test_pred.reshape(-1, 1)), lr.coef_[0], lr.intercept_


def temperature_scaling(train_pred, train_gt, test_pred, scale_max):
    """Find T that minimizes MAE on train: calibrated = (pred - 1) / T + 1, clamped to [1, scale]."""
    best_t, best_mae = 1.0, float("inf")
    for t in np.arange(0.5, 2.01, 0.01):
        cal = (train_pred - 1.0) / t + 1.0
        cal = np.clip(cal, 1, scale_max)
        mae = np.mean(np.abs(cal - train_gt))
        if mae < best_mae:
            best_mae = mae
            best_t = t
    cal_test = np.clip((test_pred - 1.0) / best_t + 1.0, 1, scale_max)
    return cal_test, best_t


def isotonic_calibration(train_pred, train_gt, test_pred, scale_max):
    """Non-parametric monotonic calibration."""
    ir = IsotonicRegression(y_min=1, y_max=scale_max, out_of_bounds="clip")
    ir.fit(train_pred, train_gt)
    return ir.predict(test_pred), ir


def evaluate(gt, pred, label=""):
    r, _ = pearsonr(gt, pred)
    mae = np.mean(np.abs(gt - pred))
    bias = np.mean(pred - gt)
    return {"label": label, "r": round(r, 4), "mae": round(mae, 4), "bias": round(bias, 4), "n": len(gt)}


def main(args):
    df = load_predictions(*args.pred_dirs)
    print(f"Loaded {len(df)} predictions across {df['dataset'].nunique()} datasets")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []

    # ── Strategy 1: Within-dataset calibration (random 50/50 split) ──
    print("\n" + "=" * 80)
    print("WITHIN-DATASET CALIBRATION (50/50 random split)")
    print("=" * 80)

    for dataset in df["dataset"].unique():
        ds = df[df["dataset"] == dataset]
        scale_max = 9 if dataset == "iaps" else 7

        for dim_name in ds["dim_name"].unique():
            sub = ds[ds["dim_name"] == dim_name].copy()
            if len(sub) < 20:
                continue

            # Random split
            np.random.seed(42)
            idx = np.random.permutation(len(sub))
            mid = len(idx) // 2
            train = sub.iloc[idx[:mid]]
            test = sub.iloc[idx[mid:]]

            gt_train, pred_train = train["gt"].values, train["pred_mean"].values
            gt_test, pred_test = test["gt"].values, test["pred_mean"].values

            cdim = canonical_dim(dim_name)
            tag = f"{dataset}/{cdim}"

            # Uncalibrated
            res_uncal = evaluate(gt_test, pred_test, f"{tag}/uncalibrated")
            results.append({**res_uncal, "dataset": dataset, "dim": cdim, "method": "uncalibrated", "scope": "within"})

            # Platt
            platt_pred, a, b = platt_scaling(pred_train, gt_train, pred_test)
            platt_pred = np.clip(platt_pred, 1, scale_max)
            res_platt = evaluate(gt_test, platt_pred, f"{tag}/platt")
            results.append({**res_platt, "dataset": dataset, "dim": cdim, "method": "platt", "scope": "within",
                           "platt_a": round(a, 4), "platt_b": round(b, 4)})

            # Temperature
            temp_pred, best_t = temperature_scaling(pred_train, gt_train, pred_test, scale_max)
            res_temp = evaluate(gt_test, temp_pred, f"{tag}/temperature")
            results.append({**res_temp, "dataset": dataset, "dim": cdim, "method": "temperature", "scope": "within",
                           "temperature_T": round(best_t, 4)})

            # Isotonic
            iso_pred, _ = isotonic_calibration(pred_train, gt_train, pred_test, scale_max)
            res_iso = evaluate(gt_test, iso_pred, f"{tag}/isotonic")
            results.append({**res_iso, "dataset": dataset, "dim": cdim, "method": "isotonic", "scope": "within"})

            print(f"  {tag:25s}: uncal mae={res_uncal['mae']:.4f} → "
                  f"platt={res_platt['mae']:.4f} temp={res_temp['mae']:.4f} iso={res_iso['mae']:.4f} "
                  f"| r: {res_uncal['r']:.4f} → {res_platt['r']:.4f} {res_temp['r']:.4f} {res_iso['r']:.4f}")

    # ── Strategy 2: Cross-dataset calibration (train on LAI-GAI, test on IAPS/NAPS) ──
    print("\n" + "=" * 80)
    print("CROSS-DATASET CALIBRATION (train on LAI-GAI, test on IAPS/NAPS)")
    print("=" * 80)

    # Only for shared dimensions (valence ≈ positive, arousal ≈ aroused)
    # This is approximate — LAI-GAI uses positive/aroused on 7-point, IAPS/NAPS use valence/arousal on 7/9-point
    # We normalize to [0,1] for cross-dataset calibration then scale back
    laigai = df[df["dataset"] == "laigai"]
    for target_ds in ["iaps", "naps"]:
        target = df[df["dataset"] == target_ds]
        if len(target) == 0:
            continue
        scale_max = 9 if target_ds == "iaps" else 7

        # Map dimensions: aroused → arousal, positive → valence (approximate)
        cross_map = {
            "aroused": "emotional arousal",
            "positive": "emotional valence",
        }
        for src_dim, tgt_dim in cross_map.items():
            src = laigai[laigai["dim_name"] == src_dim]
            tgt = target[target["dim_name"] == tgt_dim]
            if len(src) < 10 or len(tgt) < 10:
                continue

            # Normalize both to [0,1]
            src_scale = 7
            tgt_scale = scale_max
            src_pred_norm = (src["pred_mean"].values - 1) / (src_scale - 1)
            src_gt_norm = (src["gt"].values - 1) / (src_scale - 1)
            tgt_pred_norm = (tgt["pred_mean"].values - 1) / (tgt_scale - 1)
            tgt_gt = tgt["gt"].values

            # Platt in normalized space, then scale back
            lr = LinearRegression()
            lr.fit(src_pred_norm.reshape(-1, 1), src_gt_norm)
            cal_norm = lr.predict(tgt_pred_norm.reshape(-1, 1))
            cal_pred = np.clip(cal_norm * (tgt_scale - 1) + 1, 1, tgt_scale)

            cdim = canonical_dim(tgt_dim)
            tag = f"cross:laigai→{target_ds}/{cdim}"

            res_uncal = evaluate(tgt_gt, tgt["pred_mean"].values, f"{tag}/uncalibrated")
            res_cross = evaluate(tgt_gt, cal_pred, f"{tag}/platt_cross")
            results.append({**res_uncal, "dataset": target_ds, "dim": cdim, "method": "uncalibrated", "scope": "cross"})
            results.append({**res_cross, "dataset": target_ds, "dim": cdim, "method": "platt_cross", "scope": "cross"})

            print(f"  {tag:40s}: uncal mae={res_uncal['mae']:.4f} → cross_platt={res_cross['mae']:.4f} "
                  f"| r: {res_uncal['r']:.4f} → {res_cross['r']:.4f}")

    # ── Save results ──
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / "calibration_results.csv", index=False)
    print(f"\nSaved: {output_dir / 'calibration_results.csv'}")

    # Summary: best method per dataset/dim
    print("\n" + "=" * 80)
    print("BEST CALIBRATION METHOD PER DIMENSION")
    print("=" * 80)
    within = results_df[results_df["scope"] == "within"]
    for (ds, dim), grp in within.groupby(["dataset", "dim"]):
        best = grp.loc[grp["mae"].idxmin()]
        uncal = grp[grp["method"] == "uncalibrated"].iloc[0] if "uncalibrated" in grp["method"].values else None
        if uncal is not None:
            improvement = uncal["mae"] - best["mae"]
            print(f"  {ds:8s} {dim:12s}: best={best['method']:12s} mae={best['mae']:.4f} "
                  f"(was {uncal['mae']:.4f}, Δ={-improvement:+.4f}) r={best['r']:.4f}")

    with open(output_dir / "calibration_summary.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pred_dirs", nargs="+", required=True)
    p.add_argument("--output_dir", default="results/phase1/calibration")
    args = p.parse_args()
    main(args)
