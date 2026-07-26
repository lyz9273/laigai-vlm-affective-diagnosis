"""
Phase 1.3: Bayesian uncertainty analysis from MC-style repeated sampling.

Uses n=5 temperature-sampled predictions per image as a cheap epistemic
uncertainty proxy. Analyses:

1. Uncertainty-error correlation: does pred_std correlate with abs_error?
   (Spearman; positive means high-uncertainty → high-error, as expected.)
2. Selective prediction: rejecting the top-k% most uncertain predictions,
   does remaining-set MAE/r improve monotonically?
3. Reliability binning: partition predictions into pred_std quintiles,
   report mean abs_error and coverage per bin.

Usage:
    python scripts/phase1/bayesian_uncertainty.py \
        --pred_dirs results/phase1/laigai_zs results/phase1/iaps_zs results/phase1/naps_zs \
        --output_dir results/phase1/uncertainty
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def canonical_dim(d):
    return {"motivated to approach": "approach", "motivated to avoid": "avoid",
            "emotional valence": "valence", "emotional arousal": "arousal"}.get(d, d)


def load_predictions(*dirs):
    parts = []
    for d in dirs:
        p = Path(d) / "predictions.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
    return pd.concat(parts, ignore_index=True)


def selective_mae(pred_std, abs_err, pred, gt, reject_fracs=(0, 0.1, 0.2, 0.3, 0.4, 0.5)):
    n = len(pred_std)
    order = np.argsort(-pred_std)  # highest uncertainty first
    rows = []
    for rf in reject_fracs:
        k = int(n * rf)
        keep_idx = order[k:]
        if len(keep_idx) < 10:
            continue
        mae = float(np.mean(abs_err[keep_idx]))
        r = float(pearsonr(gt[keep_idx], pred[keep_idx])[0]) if len(keep_idx) > 1 else float("nan")
        rows.append({"reject_frac": rf, "n_kept": int(len(keep_idx)),
                     "mae": round(mae, 4), "r": round(r, 4)})
    return rows


def reliability_bins(pred_std, abs_err, n_bins=5):
    if len(pred_std) < n_bins * 5:
        return []
    # Use quantile bins
    try:
        edges = np.quantile(pred_std, np.linspace(0, 1, n_bins + 1))
        edges[0] -= 1e-9
        edges[-1] += 1e-9
    except Exception:
        return []
    rows = []
    for i in range(n_bins):
        mask = (pred_std > edges[i]) & (pred_std <= edges[i + 1])
        if mask.sum() < 3:
            continue
        rows.append({
            "bin": i + 1,
            "std_low": round(float(edges[i]), 4),
            "std_high": round(float(edges[i + 1]), 4),
            "n": int(mask.sum()),
            "mean_std": round(float(pred_std[mask].mean()), 4),
            "mean_abs_err": round(float(abs_err[mask].mean()), 4),
        })
    return rows


def main(args):
    df = load_predictions(*args.pred_dirs)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loaded {len(df)} predictions")
    print(f"pred_std summary: mean={df['pred_std'].mean():.4f} "
          f"frac_zero={(df['pred_std'] == 0).mean():.2%}")

    # ── 1. Uncertainty-error correlation per dim ──
    corr_rows = []
    print("\n" + "=" * 70)
    print("UNCERTAINTY-ERROR CORRELATION (pred_std vs abs_error)")
    print("=" * 70)
    for (ds, dim), grp in df.groupby(["dataset", "dim_name"]):
        if len(grp) < 20:
            continue
        std = grp["pred_std"].values
        err = grp["abs_error"].values
        # Spearman handles ties from std=0
        rho_s, p_s = spearmanr(std, err)
        rho_p, _ = pearsonr(std, err) if std.std() > 0 else (float("nan"), float("nan"))
        frac_zero = float((std == 0).mean())
        cdim = canonical_dim(dim)
        row = {"dataset": ds, "dim": cdim, "n": len(grp),
               "frac_std_zero": round(frac_zero, 4),
               "spearman_rho": round(rho_s, 4), "spearman_p": round(p_s, 6),
               "pearson_r": round(rho_p, 4) if not np.isnan(rho_p) else None}
        corr_rows.append(row)
        print(f"  {ds:8s} {cdim:10s}: n={len(grp):4d} "
              f"frac(std=0)={frac_zero:.2%} ρ_spearman={rho_s:+.4f} (p={p_s:.4f})")
    pd.DataFrame(corr_rows).to_csv(out / "uncertainty_error_correlation.csv", index=False)

    # ── 2. Selective prediction per dim ──
    print("\n" + "=" * 70)
    print("SELECTIVE PREDICTION (reject high-uncertainty, MAE on kept)")
    print("=" * 70)
    sel_rows = []
    for (ds, dim), grp in df.groupby(["dataset", "dim_name"]):
        if len(grp) < 50:
            continue
        cdim = canonical_dim(dim)
        std = grp["pred_std"].values
        err = grp["abs_error"].values
        pred = grp["pred_mean"].values
        gt = grp["gt"].values
        rows = selective_mae(std, err, pred, gt)
        for r in rows:
            r.update({"dataset": ds, "dim": cdim})
            sel_rows.append(r)
        # Print summary line: MAE at 0% vs 30% reject
        if rows:
            base = next((x for x in rows if x["reject_frac"] == 0), None)
            r30 = next((x for x in rows if x["reject_frac"] == 0.3), None)
            if base and r30:
                print(f"  {ds:8s} {cdim:10s}: MAE 0%→30% reject: "
                      f"{base['mae']:.4f} → {r30['mae']:.4f} "
                      f"(r: {base['r']:.4f} → {r30['r']:.4f})")
    pd.DataFrame(sel_rows).to_csv(out / "selective_prediction.csv", index=False)

    # ── 3. Reliability binning per dim ──
    print("\n" + "=" * 70)
    print("RELIABILITY BINS (pred_std quintiles → mean abs_err)")
    print("=" * 70)
    rel_rows = []
    for (ds, dim), grp in df.groupby(["dataset", "dim_name"]):
        if len(grp) < 50:
            continue
        cdim = canonical_dim(dim)
        bins = reliability_bins(grp["pred_std"].values, grp["abs_error"].values)
        for b in bins:
            b.update({"dataset": ds, "dim": cdim})
            rel_rows.append(b)
        if bins and len(bins) >= 2:
            b_lo, b_hi = bins[0], bins[-1]
            print(f"  {ds:8s} {cdim:10s}: q1 err={b_lo['mean_abs_err']:.4f} (std={b_lo['mean_std']:.4f}) "
                  f"→ q{len(bins)} err={b_hi['mean_abs_err']:.4f} (std={b_hi['mean_std']:.4f})")
    pd.DataFrame(rel_rows).to_csv(out / "reliability_bins.csv", index=False)

    summary = {
        "n_predictions": int(len(df)),
        "overall_frac_std_zero": float((df["pred_std"] == 0).mean()),
        "mean_pred_std": float(df["pred_std"].mean()),
        "correlation_rows": corr_rows,
    }
    with open(out / "uncertainty_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved uncertainty analysis to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pred_dirs", nargs="+", required=True)
    p.add_argument("--output_dir", default="results/phase1/uncertainty")
    args = p.parse_args()
    main(args)
