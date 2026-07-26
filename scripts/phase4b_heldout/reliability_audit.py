"""S4 reliability audit — SD/n/SEM of human ratings on 480 vs 367 subsets.

Purpose: distinguish subset-difficulty (Maciek MB7's alternative explanation
"harder to rank when range is restricted") from a genuine within-category
collapse.

We do NOT compute Spearman-Brown split-half here — the raw CSV only has
per-image mean/SD/n, not respondent-level ratings.

Outputs (results/heldout/reliability/):
  reliability_summary.csv         subset × dim: mean gt, mean SD, mean SEM, gt range
  reliability_by_category.csv     subset × dim × target_emotion: same metrics
  human_agreement_bounds.csv      approximate Pearson r ceiling per subset×dim
                                  from SEM (attenuation formula)
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[2]
MAN_DIR = REPO / "results/heldout/manifests"
OUT_DIR = REPO / "results/heldout/reliability"

DIMS = ["positive_mean", "negative_mean", "calm_mean",
        "aroused_mean", "approach_mean", "avoid_mean"]
DIM_STD = {d: d.replace("_mean", "_std") for d in DIMS}
DIM_LABEL = {
    "positive_mean": "positive",
    "negative_mean": "negative",
    "calm_mean": "calm",
    "aroused_mean": "aroused",
    "approach_mean": "approach",
    "avoid_mean": "avoid",
}


def load_full():
    from preflight_manifest import load_full_laigai  # local sibling
    return load_full_laigai()


def summarize(df: pd.DataFrame, subset_label: str) -> pd.DataFrame:
    rows = []
    for dim in DIMS:
        std_col = DIM_STD[dim]
        gt = df[dim].dropna()
        if std_col in df.columns:
            sd = df[std_col].dropna()
        else:
            sd = pd.Series([np.nan])
        # Per-image effective n (from LAI-GAI raw column 'n', 50-70/img)
        n_col = "n"
        if n_col in df.columns:
            n = df[n_col].dropna()
            sem = df[std_col] / np.sqrt(df[n_col])
            sem = sem.dropna()
        else:
            n = pd.Series([np.nan])
            sem = pd.Series([np.nan])
        # Human-agreement ceiling via attenuation: rho_max = sqrt(reliability),
        # where reliability = 1 - mean_sem^2 / var(gt) (Nunnally 1978 approximation)
        gt_var = float(gt.var(ddof=1)) if gt.size > 1 else np.nan
        mean_sem2 = float((sem ** 2).mean()) if sem.size else np.nan
        if gt_var and gt_var > 0 and np.isfinite(mean_sem2):
            reliability = max(0.0, 1.0 - mean_sem2 / gt_var)
            rho_ceiling = float(np.sqrt(reliability))
        else:
            reliability = np.nan
            rho_ceiling = np.nan

        rows.append(dict(
            subset=subset_label,
            dim=DIM_LABEL[dim],
            n_images=len(gt),
            gt_mean=float(gt.mean()) if gt.size else np.nan,
            gt_sd=float(gt.std(ddof=1)) if gt.size > 1 else np.nan,
            gt_var=gt_var,
            gt_range=float(gt.max() - gt.min()) if gt.size else np.nan,
            mean_within_sd=float(sd.mean()) if sd.size else np.nan,
            mean_within_sem=float(sem.mean()) if sem.size else np.nan,
            mean_n_raters=float(n.mean()) if n.size else np.nan,
            approx_reliability=reliability,
            approx_rho_ceiling=rho_ceiling,
        ))
    return pd.DataFrame(rows)


def summarize_by_category(df: pd.DataFrame, subset_label: str) -> pd.DataFrame:
    cat_col = "target_emotion"
    if cat_col not in df.columns:
        return pd.DataFrame()
    rows = []
    for cat, g in df.groupby(cat_col):
        for dim in DIMS:
            std_col = DIM_STD[dim]
            gt = g[dim].dropna()
            if len(gt) < 2:
                continue
            sd = g[std_col] if std_col in g.columns else pd.Series([np.nan])
            if "n" in g.columns:
                sem = g[std_col] / np.sqrt(g["n"])
            else:
                sem = pd.Series([np.nan])
            gt_var = float(gt.var(ddof=1))
            mean_sem2 = float((sem ** 2).mean()) if sem.size else np.nan
            if gt_var > 0 and np.isfinite(mean_sem2):
                reliability = max(0.0, 1.0 - mean_sem2 / gt_var)
                rho_ceiling = float(np.sqrt(reliability))
            else:
                reliability = np.nan
                rho_ceiling = np.nan
            rows.append(dict(
                subset=subset_label,
                dim=DIM_LABEL[dim],
                target_emotion=cat,
                n_images=len(gt),
                gt_mean=float(gt.mean()),
                gt_sd=float(gt.std(ddof=1)),
                gt_var=gt_var,
                gt_range=float(gt.max() - gt.min()),
                mean_within_sd=float(sd.dropna().mean()) if sd.dropna().size else np.nan,
                mean_within_sem=float(sem.dropna().mean()) if sem.dropna().size else np.nan,
                approx_reliability=reliability,
                approx_rho_ceiling=rho_ceiling,
            ))
    return pd.DataFrame(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Reuse loader from preflight_manifest.py (adds target_emotion + n col from raw)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from preflight_manifest import load_full_laigai
    full = load_full_laigai()
    orig_paths = set(pd.read_csv(MAN_DIR / "original_480.csv")["image_path"])
    orig_df = full[full["image_path"].isin(orig_paths)].reset_index(drop=True)
    held_df = full[~full["image_path"].isin(orig_paths)].reset_index(drop=True)

    print(f"[data] original_480 n={len(orig_df)}, heldout_367 n={len(held_df)}")

    # Overall summary
    summary = pd.concat([
        summarize(orig_df, "original_480"),
        summarize(held_df, "heldout_367"),
    ], ignore_index=True)
    summary.to_csv(OUT_DIR / "reliability_summary.csv", index=False)
    print("\n=== Overall reliability (subset × dim) ===")
    print(summary.to_string(index=False,
                            float_format=lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)))

    # By-category summary
    by_cat = pd.concat([
        summarize_by_category(orig_df, "original_480"),
        summarize_by_category(held_df, "heldout_367"),
    ], ignore_index=True)
    by_cat.to_csv(OUT_DIR / "reliability_by_category.csv", index=False)
    print(f"\n=== By category: {len(by_cat)} rows (subset × dim × category) ===")

    # Human-agreement bound comparison table
    bound = summary.pivot(index="dim", columns="subset",
                         values="approx_rho_ceiling").round(3)
    bound.columns = [f"ceiling_{c}" for c in bound.columns]
    gt_sd = summary.pivot(index="dim", columns="subset",
                          values="gt_sd").round(3)
    gt_sd.columns = [f"gt_sd_{c}" for c in gt_sd.columns]
    delta = summary.pivot(index="dim", columns="subset",
                          values="gt_range").round(3)
    delta.columns = [f"gt_range_{c}" for c in delta.columns]
    combined = pd.concat([bound, gt_sd, delta], axis=1)
    combined.to_csv(OUT_DIR / "human_agreement_bounds.csv")
    print("\n=== Human agreement upper bound (approx) ===")
    print(combined.to_string())

    print(f"\n[DONE] outputs in {OUT_DIR}")


if __name__ == "__main__":
    main()
