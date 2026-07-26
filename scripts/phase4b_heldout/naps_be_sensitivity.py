"""S9 MB6 sensitivity — NAPS 6-emotion (NAPS-BE) context-aware calibration.

Compares against the v22 quadrant analysis on the same NAPS labeled subset
(510 out of 1,356 images).

For each affective dimension (valence + arousal on the 1-7 scale):
  raw                    — no calibration
  global_iso             — one isotonic map fit on the whole labeled subset
  quadrant_iso           — per-quadrant isotonic map (v22-style, oracle partition)
  be_emotion_iso         — per-6-emotion isotonic map (MB6-requested partition)
                           with min-cell fallback (anger/surprise/fear <20 → global)
  be_cat_mean            — per-emotion mean of gt (predict cat mean, train-only)
  quadrant_cat_mean      — per-quadrant mean of gt (train-only)

All calibration uses 5-fold CV; pool fold predictions before r.

Reports:
  - per-dim r + MAE for each method (both the labeled subset and, for context,
    the full-1356 quadrant analysis)
  - coverage (n per emotion, per quadrant)
  - labeled vs unlabeled baseline valence / arousal / prediction error
    (selection-concern audit)
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold


NAPS_WITH_BE = Path("/scr/user/lyz9273/LAI-GAI/data/raw/naps_real_with_be.csv")
PREDS_NAPS = Path("/scr/user/lyz9273/LAI-GAI-vlm/results/phase1/naps_zs/predictions.csv")
OUT_DIR = Path("/scr/user/lyz9273/LAI-GAI-vlm/results/heldout/mb6_sensitivity")

SCALE_MAX = 7  # NAPS uses 1-7


def r_or_nan(g, p):
    if len(g) < 2 or np.std(g) == 0 or np.std(p) == 0:
        return float("nan")
    return float(pearsonr(g, p)[0])


def within_cat_macro(g, p, c, min_n=5):
    rs = []
    for u in np.unique(c):
        m = c == u
        if m.sum() < min_n:
            continue
        r = r_or_nan(g[m], p[m])
        if np.isfinite(r):
            rs.append(r)
    return float(np.mean(rs)) if rs else float("nan")


def fit_maps(pr_tr, gt_tr, cats_tr, min_cat_n=30, min_unique_pred=10):
    """Return dict: global_iso + per-cat iso (fallback to global if unstable) + per-cat means.

    pre-registered stability rule:
      - training count in category >= 30
      - >= 10 distinct predictor values
      - finite predictor + gt values

    global_mean stored explicitly so unseen-category cat_mean fallback is
    the TRAINING-SET mean (not the unweighted mean of category means).
    """
    ir_global = IsotonicRegression(y_min=1, y_max=SCALE_MAX, out_of_bounds="clip")
    ir_global.fit(pr_tr, gt_tr)
    per_cat_iso, cat_mean = {}, {}
    unstable = []
    for c in np.unique(cats_tr):
        m = cats_tr == c
        n = int(m.sum())
        cat_mean[c] = float(gt_tr[m].mean())
        pr_c = pr_tr[m]; gt_c = gt_tr[m]
        n_uniq = int(np.unique(pr_c).size)
        finite = bool(np.all(np.isfinite(pr_c)) and np.all(np.isfinite(gt_c)))
        stable = (n >= min_cat_n) and (n_uniq >= min_unique_pred) and finite
        if stable:
            ir = IsotonicRegression(y_min=1, y_max=SCALE_MAX, out_of_bounds="clip")
            ir.fit(pr_c, gt_c)
            per_cat_iso[c] = ir
        else:
            per_cat_iso[c] = ir_global
            unstable.append((c, n, n_uniq))
    return dict(global_iso=ir_global, per_cat_iso=per_cat_iso,
                cat_mean=cat_mean,
                global_mean=float(np.mean(gt_tr)),
                unstable=unstable)


def apply_maps(pr_te, cats_te, maps):
    """unseen-category cat_mean fallback = train-set global mean,
    NOT the unweighted mean of category means (which would ignore class imbalance)."""
    raw = pr_te.copy()
    gi = np.clip(maps["global_iso"].predict(pr_te), 1, SCALE_MAX)
    ci = raw.copy()
    cm = np.zeros_like(pr_te, dtype=float)
    for c in np.unique(cats_te):
        m = cats_te == c
        ir = maps["per_cat_iso"].get(c, maps["global_iso"])
        ci[m] = ir.predict(pr_te[m])
        cm[m] = maps["cat_mean"].get(c, maps["global_mean"])
    return raw, gi, np.clip(ci, 1, SCALE_MAX), cm


def cv_partition(df, cat_col, n_folds=5, seed=42):
    d = df.copy().reset_index(drop=True)
    d["fold"] = -1
    rng = np.random.RandomState(seed)
    for c, g in d.groupby(cat_col):
        idx = g.index.to_numpy()
        rng.shuffle(idx)
        for j, ii in enumerate(idx):
            d.loc[ii, "fold"] = j % n_folds
    return d


def cross_val_calibrate(df, cat_col, dim, n_folds=5, seed=42, min_cat_n=30):
    """CV, pool predictions. Returns dict of pooled arrays + unstable log."""
    d = cv_partition(df, cat_col, n_folds, seed)
    pool = {m: [] for m in ["raw", "global_iso", "per_cat_iso", "cat_mean"]}
    pool_gt, pool_cats = [], []
    unstable_folds = []
    for k in range(n_folds):
        tr = d[d.fold != k]
        te = d[d.fold == k]
        if len(tr) < 20 or len(te) < 5:
            continue
        maps = fit_maps(tr[dim + "_pred"].values, tr[dim + "_gt"].values,
                        tr[cat_col].values, min_cat_n=min_cat_n)
        unstable_folds.append(maps["unstable"])
        raw, gi, ci, cm = apply_maps(te[dim + "_pred"].values,
                                     te[cat_col].values, maps)
        pool["raw"].extend(raw.tolist())
        pool["global_iso"].extend(gi.tolist())
        pool["per_cat_iso"].extend(ci.tolist())
        pool["cat_mean"].extend(cm.tolist())
        pool_gt.extend(te[dim + "_gt"].values.tolist())
        pool_cats.extend(te[cat_col].values.tolist())
    gt = np.array(pool_gt); cats = np.array(pool_cats)
    rows = []
    for method, vals in pool.items():
        arr = np.array(vals)
        # cat_mean produces constant predictions within each category,
        # so within-category r is mathematically undefined. Any observed
        # non-zero value is fold-noise (each fold gives a slightly different
        # train-set category mean). Report as N/A.
        if method == "cat_mean":
            wcr = float("nan")
        else:
            wcr = within_cat_macro(gt, arr, cats)
        rows.append(dict(
            dim=dim, cat_col=cat_col, method=method,
            overall_r=r_or_nan(gt, arr),
            within_cat_r=wcr,
            mae=float(np.mean(np.abs(arr - gt))),
            n=int(len(arr)),
        ))
    return rows, unstable_folds


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    naps = pd.read_csv(NAPS_WITH_BE)
    preds = pd.read_csv(PREDS_NAPS)

    # Pivot predictions to per-image. Preds have Linux paths, naps_be has Windows paths;
    # join on basename (image_filename).
    preds["basename"] = preds["image_path"].apply(os.path.basename)
    v_pred = preds[preds.dim_name == "emotional valence"][["basename", "gt", "pred_mean"]]\
        .rename(columns={"gt": "valence_gt", "pred_mean": "valence_pred"})
    a_pred = preds[preds.dim_name == "emotional arousal"][["basename", "gt", "pred_mean"]]\
        .rename(columns={"gt": "arousal_gt", "pred_mean": "arousal_pred"})
    per_img = v_pred.merge(a_pred, on="basename", how="inner")

    # Join with naps meta on image_filename
    naps_meta = naps[["image_filename", "be_dominant_emotion", "be_type",
                      "be_description",
                      "valence_raw", "arousal_raw", "category"]].copy()
    naps_meta = naps_meta.rename(columns={"image_filename": "basename"})
    df = per_img.merge(naps_meta, on="basename", how="inner")
    print(f"[data] NAPS predictions merged: {len(df)} images with both dims")

    # Quadrant assignment BEFORE splitting labeled/unlabeled (so both partitions
    # are available for downstream calibration).
    v_med = df["valence_gt"].median()
    a_med = df["arousal_gt"].median()
    df["quadrant"] = df.apply(
        lambda r: ("HV" if r["valence_gt"] >= v_med else "LV")
                 + "_" + ("HA" if r["arousal_gt"] >= a_med else "LA"), axis=1)

    # Note: use NAPS-BE's OFFICIAL CI-based classification (be_type=='BE'
    # means the image passed the single-emotion CI test). Blended/undifferentiated
    # images (be_type in emo2..emo6) are excluded from the emotion-partition
    # analysis rather than being force-labelled via argmax.
    lab = df[df.be_type == "BE"].copy()      # 368 single-emotion images
    blended = df[(df.be_type.notna()) & (df.be_type != "BE")].copy()  # 142 blended
    unlab = df[df.be_type.isna()].copy()     # 846 without any NAPS-BE label
    print(f"\n=== SELECTION AUDIT — CI-clean single-emotion ({len(lab)}) "
          f"vs blended ({len(blended)}) vs unlabeled ({len(unlab)}) ===")
    audit_rows = []
    for tag, sub in [("single_emotion", lab), ("blended", blended), ("unlabeled", unlab)]:
        for dim in ["valence", "arousal"]:
            gt = sub[f"{dim}_gt"].values
            pr = sub[f"{dim}_pred"].values
            audit_rows.append(dict(
                subset=tag, dim=dim, n=len(sub),
                gt_mean=round(float(np.mean(gt)),3),
                gt_sd=round(float(np.std(gt, ddof=1)),3),
                mae=round(float(np.mean(np.abs(pr-gt))),3),
                r=round(r_or_nan(gt, pr),3),
            ))
    audit_df = pd.DataFrame(audit_rows)
    print(audit_df.to_string(index=False))
    audit_df.to_csv(OUT_DIR / "selection_audit.csv", index=False)

    # Coverage — report FOLD-LEVEL eligibility, not full-n.
    print(f"\n=== NAPS-BE coverage — CI-clean single-emotion subset (n={len(lab)}) ===")
    ct = lab["be_description"].value_counts()
    print(ct.to_string())
    fold_thresh = int(np.ceil(30 * 5 / 4))
    coverage = pd.DataFrame({
        "emotion": ct.index, "n_total": ct.values,
        "n_train_approx (4/5)": [int(n * 4 / 5) for n in ct.values],
        f"gets_per_cat_iso (n_total>={fold_thresh})": [n >= fold_thresh for n in ct.values],
    })
    coverage.to_csv(OUT_DIR / "coverage.csv", index=False)
    print(coverage.to_string(index=False))

    # emotion partition column: use published dominant emotion from
    # NAPS-BE (be_description), NOT argmax overwrite. Only fits per-emotion isotonic
    # for categories meeting n>=30 & unique_pred>=10.
    lab["emotion_partition"] = lab["be_description"]

    all_results = []
    for cat_col in ["quadrant", "emotion_partition"]:
        for dim in ["valence", "arousal"]:
            print(f"\n=== 5-FOLD CV: cat={cat_col}  dim={dim} on CI-clean subset (n={len(lab)}) ===")
            rows, unstable = cross_val_calibrate(lab, cat_col, dim, n_folds=5, seed=42, min_cat_n=30)
            for r in rows:
                r["subset"] = "labeled_510"
                all_results.append(r)
                print(f"  {r['method']:14s} overall_r={r['overall_r']:.3f}"
                      f" within_r={r['within_cat_r']:.3f} mae={r['mae']:.3f} n={r['n']}")
            if any(unstable):
                print(f"  unstable per-cat cells (fell back to global iso):",
                      sorted({e for uf in unstable for e in uf}))

    res_df = pd.DataFrame(all_results)
    res_df.to_csv(OUT_DIR / "calibration_by_partition.csv", index=False)

    # Compare quadrant vs BE partition side-by-side
    piv = res_df.pivot_table(index=["dim", "method"], columns="cat_col",
                              values="overall_r").round(3)
    print(f"\n=== SIDE-BY-SIDE overall_r: quadrant vs be_dominant_emotion ===")
    print(piv.to_string())

    piv_w = res_df.pivot_table(index=["dim", "method"], columns="cat_col",
                                values="within_cat_r").round(3)
    print(f"\n=== SIDE-BY-SIDE within_cat_r: quadrant vs be_dominant_emotion ===")
    print(piv_w.to_string())

    print(f"\n[DONE] outputs in {OUT_DIR}")


if __name__ == "__main__":
    main()
