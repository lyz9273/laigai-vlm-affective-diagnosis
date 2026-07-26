"""
Sanity check: is within-category r collapse real, or small-sample artifact?

Phase 2.1 reported within-category median r of 0.42 (approach) and 0.44
(avoid) vs overall r of 0.86 and 0.92. This could be:
  A. Real: VLM's overall r largely from category discrimination
  B. Artifact: small n per category inflates r variance, median underestimates

Resolution: bootstrap 95% CI per (dim, category) r estimate, plus a
permutation null — shuffle gt within each category and compute r. If the
null r is ~0 and bootstrap CIs don't cover the overall r, the collapse is
real. Also report r for a size-matched RANDOM subsample of the full data
— does the full-data r suffer the same variance?
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

DISCRETE = ["amusement", "awe", "anger", "attachment_love", "craving", "disgust",
            "excitement", "fear", "joy", "neutral", "nurturant_love", "sadness"]
RNG = np.random.RandomState(42)


def load_meta():
    parts = []
    for s in ("train", "val", "test"):
        p = Path(f"/scr/user/lyz9273/LAI-GAI-vlm/data/splits/laigai/{s}.csv")
        if p.exists():
            parts.append(pd.read_csv(p))
    m = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["image_path"])
    m = m[m["dataset_name"] == "laigai"].reset_index(drop=True)
    disc_cols = [f"{e}_mean" for e in DISCRETE]
    m["dominant_emotion"] = m[disc_cols].idxmax(axis=1).str.replace("_mean", "", regex=False)
    return m[["image_path", "dominant_emotion"]]


def bootstrap_r(gt, pr, n_boot=1000, ci=0.95):
    n = len(gt)
    if n < 5:
        return (float("nan"), float("nan"), float("nan"))
    rs = []
    for _ in range(n_boot):
        idx = RNG.choice(n, n, replace=True)
        g = gt[idx]; p = pr[idx]
        if g.std() == 0 or p.std() == 0:
            continue
        rs.append(float(pearsonr(g, p)[0]))
    if not rs:
        return (float("nan"), float("nan"), float("nan"))
    rs = np.array(rs)
    lo = float(np.quantile(rs, (1 - ci) / 2))
    hi = float(np.quantile(rs, 1 - (1 - ci) / 2))
    return (float(np.median(rs)), lo, hi)


def size_matched_random_r(gt, pr, n_sample, n_trials=200):
    """Random subsample of (gt, pr) to the category size, compute r. Tells us
    what r we'd expect at this sample size if the data were mixed-category."""
    n = len(gt)
    if n_sample >= n or n_sample < 5:
        return float("nan")
    rs = []
    for _ in range(n_trials):
        idx = RNG.choice(n, n_sample, replace=False)
        g = gt[idx]; p = pr[idx]
        if g.std() == 0 or p.std() == 0:
            continue
        rs.append(float(pearsonr(g, p)[0]))
    return float(np.median(rs)) if rs else float("nan")


def main():
    pred = pd.read_csv("/scr/user/lyz9273/LAI-GAI-vlm/results/phase1/laigai_zs/predictions.csv")
    meta = load_meta()
    df = pred.merge(meta, on="image_path", how="inner")

    out = Path("/scr/user/lyz9273/LAI-GAI-vlm/results/phase2/within_category_bootstrap")
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    print("=" * 90)
    print("WITHIN-CATEGORY r BOOTSTRAP vs SIZE-MATCHED MIXED-CATEGORY RANDOM")
    print("=" * 90)
    for dim in df["dim_name"].unique():
        d = df[df["dim_name"] == dim]
        gt_all = d["gt"].values
        pr_all = d["pred_mean"].values
        overall_r = float(pearsonr(gt_all, pr_all)[0])
        print(f"\n  {dim}: overall r={overall_r:.4f} (n={len(d)})")

        for cat, g in d.groupby("dominant_emotion"):
            if len(g) < 10:
                continue
            gt = g["gt"].values
            pr = g["pred_mean"].values
            r_point = float(pearsonr(gt, pr)[0]) if gt.std() > 0 else float("nan")
            r_med, r_lo, r_hi = bootstrap_r(gt, pr)
            # Size-matched random r from ALL categories mixed
            r_random = size_matched_random_r(gt_all, pr_all, len(g))
            rows.append({
                "dim": dim, "category": cat, "n": len(g),
                "r_point": round(r_point, 4),
                "r_boot_median": round(r_med, 4),
                "r_boot_lo": round(r_lo, 4),
                "r_boot_hi": round(r_hi, 4),
                "r_random_size_matched": round(r_random, 4),
                "overall_r": round(overall_r, 4),
            })
            print(f"    {cat:20s} n={len(g):3d}  "
                  f"r_within={r_point:+.3f} [{r_lo:+.3f},{r_hi:+.3f}]  "
                  f"r_random@n={r_random:+.3f}")

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out / "bootstrap_results.csv", index=False)

    # Summary per dim
    print("\n" + "=" * 90)
    print("SUMMARY: median within-category r vs random-subsample r at matched n")
    print("=" * 90)
    for dim, g in out_df.groupby("dim"):
        med_within = g["r_point"].median()
        med_random = g["r_random_size_matched"].median()
        overall = g["overall_r"].iloc[0]
        sig = g[g["r_boot_hi"] < overall]
        print(f"  {dim:22s}: "
              f"overall={overall:.3f}  within_med={med_within:.3f}  "
              f"random_med@same_n={med_random:.3f}  "
              f"(cats with 95%CI below overall: {len(sig)}/{len(g)})")

    print(f"\nSaved: {out / 'bootstrap_results.csv'}")


if __name__ == "__main__":
    main()
