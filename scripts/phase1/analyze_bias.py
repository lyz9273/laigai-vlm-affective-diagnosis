"""
Phase 1.1: Analyze systematic bias from saved per-image predictions.

Reads predictions.csv files from all datasets, produces:
1. Per-dimension signed error statistics
2. Bias by GT intensity bin (where is overestimation worst?)
3. Summary table for paper
4. Visualization-ready data

Usage:
    python scripts/phase1/analyze_bias.py \
        --pred_dirs results/phase1/laigai_zs results/phase1/iaps_zs results/phase1/naps_zs \
        --output_dir results/phase1/bias_analysis
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def load_predictions(*pred_dirs: str) -> pd.DataFrame:
    parts = []
    for d in pred_dirs:
        p = Path(d) / "predictions.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
        else:
            print(f"Warning: {p} not found, skipping")
    if not parts:
        raise FileNotFoundError("No predictions.csv found")
    return pd.concat(parts, ignore_index=True)


def canonical_dim(dim_name: str) -> str:
    return {
        "motivated to approach": "approach",
        "motivated to avoid": "avoid",
        "emotional valence": "valence",
        "emotional arousal": "arousal",
    }.get(dim_name, dim_name)


def analyze_bias(df: pd.DataFrame, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Per-dimension, per-dataset bias summary ──
    print("\n" + "=" * 80)
    print("PER-DIMENSION BIAS ANALYSIS")
    print("=" * 80)

    summary_rows = []
    for (dataset, dim_name), grp in df.groupby(["dataset", "dim_name"]):
        if len(grp) < 10:
            continue
        r, _ = pearsonr(grp["gt"], grp["pred_mean"])
        s, _ = spearmanr(grp["gt"], grp["pred_mean"])
        mae = grp["abs_error"].mean()
        mean_bias = grp["signed_error"].mean()
        std_bias = grp["signed_error"].std()
        gt_mean = grp["gt"].mean()
        gt_std = grp["gt"].std()
        pred_mean = grp["pred_mean"].mean()
        pred_std = grp["pred_mean"].std()
        # Fraction overestimated
        frac_over = (grp["signed_error"] > 0).mean()

        row = {
            "dataset": dataset,
            "dim": canonical_dim(dim_name),
            "dim_raw": dim_name,
            "n": len(grp),
            "pearson_r": round(r, 4),
            "spearman_r": round(s, 4),
            "mae": round(mae, 4),
            "mean_bias": round(mean_bias, 4),
            "std_bias": round(std_bias, 4),
            "gt_mean": round(gt_mean, 4),
            "gt_std": round(gt_std, 4),
            "pred_mean": round(pred_mean, 4),
            "pred_std": round(pred_std, 4),
            "frac_overestimated": round(frac_over, 4),
        }
        summary_rows.append(row)
        print(f"  {dataset:8s} {dim_name:28s}: r={r:.4f} mae={mae:.4f} "
              f"bias={mean_bias:+.4f} over={frac_over:.1%} "
              f"GT={gt_mean:.2f}±{gt_std:.2f} Pred={pred_mean:.2f}±{pred_std:.2f}")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "bias_summary.csv", index=False)
    print(f"\nSaved: {output_dir / 'bias_summary.csv'}")

    # ── 2. Bias by GT intensity bin ──
    print("\n" + "=" * 80)
    print("BIAS BY GT INTENSITY BIN")
    print("=" * 80)

    bin_rows = []
    for (dataset, dim_name), grp in df.groupby(["dataset", "dim_name"]):
        if len(grp) < 10:
            continue
        # Determine scale
        scale = 9 if dataset == "iaps" else 7
        # Create bins
        bins = list(range(1, scale + 2))  # [1,2,3,...,scale+1]
        labels = [f"[{b},{b+1})" for b in range(1, scale + 1)]
        grp = grp.copy()
        grp["gt_bin"] = pd.cut(grp["gt"], bins=bins, labels=labels, right=False)

        for bin_label, bgrp in grp.groupby("gt_bin", observed=True):
            if len(bgrp) < 3:
                continue
            bin_rows.append({
                "dataset": dataset,
                "dim": canonical_dim(dim_name),
                "gt_bin": bin_label,
                "n": len(bgrp),
                "mean_bias": round(bgrp["signed_error"].mean(), 4),
                "mae": round(bgrp["abs_error"].mean(), 4),
                "gt_mean": round(bgrp["gt"].mean(), 4),
                "pred_mean": round(bgrp["pred_mean"].mean(), 4),
            })

    bin_df = pd.DataFrame(bin_rows)
    bin_df.to_csv(output_dir / "bias_by_bin.csv", index=False)
    print(f"Saved: {output_dir / 'bias_by_bin.csv'}")

    # Print key findings
    print("\n" + "=" * 80)
    print("KEY FINDINGS")
    print("=" * 80)

    # Overall overestimation
    overall_bias = df["signed_error"].mean()
    overall_frac_over = (df["signed_error"] > 0).mean()
    print(f"  Overall mean signed error: {overall_bias:+.4f}")
    print(f"  Fraction of predictions overestimated: {overall_frac_over:.1%}")

    # Worst overestimation by dim
    if len(summary_df) > 0:
        worst = summary_df.loc[summary_df["mean_bias"].idxmax()]
        print(f"  Worst overestimation: {worst['dataset']} {worst['dim']} (bias={worst['mean_bias']:+.4f})")
        best = summary_df.loc[summary_df["mean_bias"].idxmin()]
        print(f"  Least overestimation: {best['dataset']} {best['dim']} (bias={best['mean_bias']:+.4f})")

    # Arousal-specific
    arousal_rows = summary_df[summary_df["dim"].isin(["aroused", "arousal"])]
    if len(arousal_rows) > 0:
        print(f"\n  AROUSAL across datasets:")
        for _, row in arousal_rows.iterrows():
            print(f"    {row['dataset']:8s}: r={row['pearson_r']:.4f} bias={row['mean_bias']:+.4f} "
                  f"GT_std={row['gt_std']:.4f}")

    # ── 3. Per-image signed error distribution for plotting ──
    df[["dataset", "dim_name", "gt", "pred_mean", "signed_error", "abs_error", "pred_std"]].to_csv(
        output_dir / "per_image_errors.csv", index=False
    )
    print(f"\nSaved: {output_dir / 'per_image_errors.csv'}")

    # ── 4. Summary JSON ──
    analysis = {
        "overall_mean_bias": round(overall_bias, 4),
        "overall_frac_overestimated": round(overall_frac_over, 4),
        "n_total_predictions": len(df),
        "datasets": list(df["dataset"].unique()),
        "per_dim_summary": summary_rows,
    }
    with open(output_dir / "analysis.json", "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"Saved: {output_dir / 'analysis.json'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pred_dirs", nargs="+", required=True)
    p.add_argument("--output_dir", default="results/phase1/bias_analysis")
    args = p.parse_args()
    df = load_predictions(*args.pred_dirs)
    analyze_bias(df, Path(args.output_dir))
