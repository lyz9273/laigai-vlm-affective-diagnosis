"""
Robustness check: 5-fold CV for context-aware calibration.

Single 50/50 split produced striking aroused r=0.65 via context_iso.
Needed: is this a stable effect or single-split artifact?

Protocol: stratified 5-fold CV by (dim, dominant_emotion), report mean±std
of r and MAE across folds for uncalibrated / global_iso / context_iso.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

DISCRETE = ["amusement", "awe", "anger", "attachment_love", "craving", "disgust",
            "excitement", "fear", "joy", "neutral", "nurturant_love", "sadness"]


def load_meta(splits_dir):
    parts = []
    for s in ("train", "val", "test"):
        p = Path(splits_dir) / f"{s}.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
    df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["image_path"])
    df = df[df["dataset_name"] == "laigai"].reset_index(drop=True)
    disc_cols = [f"{e}_mean" for e in DISCRETE]
    df["dominant_emotion"] = df[disc_cols].idxmax(axis=1).str.replace("_mean", "", regex=False)
    return df[["image_path", "dominant_emotion"]]


def eval_metrics(gt, pr):
    if len(gt) < 2 or gt.std() == 0 or pr.std() == 0:
        return float("nan"), float("nan")
    r = float(pearsonr(gt, pr)[0])
    mae = float(np.mean(np.abs(pr - gt)))
    return r, mae


def main():
    pred = pd.read_csv("/scr/user/lyz9273/LAI-GAI-vlm/results/phase1/laigai_zs/predictions.csv")
    meta = load_meta("/scr/user/lyz9273/LAI-GAI-vlm/data/splits/laigai")
    df = pred.merge(meta, on="image_path", how="inner")
    out = Path("/scr/user/lyz9273/LAI-GAI-vlm/results/phase1/context_calibration_cv")
    out.mkdir(parents=True, exist_ok=True)

    n_folds = 5
    rows = []
    for dim in df["dim_name"].unique():
        d = df[df["dim_name"] == dim].reset_index(drop=True)
        if len(d) < 50:
            continue

        # Stratify folds by dominant_emotion so every fold has diverse categories
        d["fold"] = -1
        rng = np.random.RandomState(42)
        for cat, g in d.groupby("dominant_emotion"):
            idx = g.index.to_numpy()
            rng.shuffle(idx)
            for j, ii in enumerate(idx):
                d.loc[ii, "fold"] = j % n_folds

        per_fold = {m: [] for m in ["uncal", "global_iso", "context_iso"]}
        per_fold_mae = {m: [] for m in ["uncal", "global_iso", "context_iso"]}

        for k in range(n_folds):
            train = d[d["fold"] != k]
            test = d[d["fold"] == k]
            if len(train) < 20 or len(test) < 5:
                continue
            gt_tr, pr_tr = train["gt"].values, train["pred_mean"].values
            gt_te, pr_te = test["gt"].values, test["pred_mean"].values

            # Uncalibrated
            r, m = eval_metrics(gt_te, pr_te)
            per_fold["uncal"].append(r); per_fold_mae["uncal"].append(m)

            # Global iso
            ir = IsotonicRegression(y_min=1, y_max=7, out_of_bounds="clip")
            ir.fit(pr_tr, gt_tr)
            cal_g = ir.predict(pr_te)
            r, m = eval_metrics(gt_te, cal_g)
            per_fold["global_iso"].append(r); per_fold_mae["global_iso"].append(m)

            # Context iso
            cal_c = pr_te.copy()
            test_cats = test["dominant_emotion"].values
            for cat in np.unique(test_cats):
                mask_tr = train["dominant_emotion"].values == cat
                if mask_tr.sum() < 5:
                    ir_c = ir
                else:
                    try:
                        ir_c = IsotonicRegression(y_min=1, y_max=7, out_of_bounds="clip")
                        ir_c.fit(pr_tr[mask_tr], gt_tr[mask_tr])
                    except Exception:
                        ir_c = ir
                mask_te = test_cats == cat
                cal_c[mask_te] = ir_c.predict(pr_te[mask_te])
            cal_c = np.clip(cal_c, 1, 7)
            r, m = eval_metrics(gt_te, cal_c)
            per_fold["context_iso"].append(r); per_fold_mae["context_iso"].append(m)

        for method in per_fold:
            rs = np.array(per_fold[method], dtype=float)
            mes = np.array(per_fold_mae[method], dtype=float)
            rows.append({
                "dim": dim, "method": method,
                "r_mean": round(float(np.nanmean(rs)), 4),
                "r_std": round(float(np.nanstd(rs)), 4),
                "mae_mean": round(float(np.nanmean(mes)), 4),
                "mae_std": round(float(np.nanstd(mes)), 4),
                "n_folds": int(np.sum(~np.isnan(rs))),
            })

    res = pd.DataFrame(rows)
    res.to_csv(out / "cv_results.csv", index=False)

    print("=" * 80)
    print("5-FOLD CV CONTEXT CALIBRATION (mean ± std across folds)")
    print("=" * 80)
    for dim in res["dim"].unique():
        g = res[res["dim"] == dim]
        u = g[g["method"] == "uncal"].iloc[0]
        gi = g[g["method"] == "global_iso"].iloc[0]
        ci = g[g["method"] == "context_iso"].iloc[0]
        print(f"\n  {dim}:")
        print(f"    uncal:       r={u['r_mean']:.4f}±{u['r_std']:.3f} mae={u['mae_mean']:.4f}±{u['mae_std']:.3f}")
        print(f"    global_iso:  r={gi['r_mean']:.4f}±{gi['r_std']:.3f} mae={gi['mae_mean']:.4f}±{gi['mae_std']:.3f}")
        print(f"    context_iso: r={ci['r_mean']:.4f}±{ci['r_std']:.3f} mae={ci['mae_mean']:.4f}±{ci['mae_std']:.3f}  "
              f"(Δr vs global: {ci['r_mean']-gi['r_mean']:+.4f})")

    print(f"\nSaved: {out / 'cv_results.csv'}")


if __name__ == "__main__":
    main()
