"""S9 MB6 sensitivity — IAPS Mikels 2005 emotion-partition calibration.

Parallel to naps_be_sensitivity.py but for IAPS (1-9 scale).
Pre-registered stability rule: per-emotion isotonic only when
n >= 30 AND unique predictor values >= 10 in the training fold.
Otherwise fall back to dataset-level global isotonic.

Mikels 2005 codes:
  Single-letter = single-emotion (CI-clean): Am, Aw, C, E (positive) / A, D, F, S (negative)
  Multi-letter  = blended (e.g., DF, AmC)
  U             = undifferentiated
DO NOT re-assign U/blended via argmax. Report them as separate
subsets and exclude from the per-emotion partition analysis.
"""
from __future__ import annotations
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.isotonic import IsotonicRegression


IAPS_WITH_MK = Path("/scr/user/lyz9273/LAI-GAI/data/raw/iaps_real_with_mk.csv")
PREDS_IAPS = Path("/scr/user/lyz9273/LAI-GAI-vlm/results/phase1/iaps_zs/predictions.csv")
OUT_DIR = Path("/scr/user/lyz9273/LAI-GAI-vlm/results/heldout/mb6_sensitivity_iaps")

SCALE_MAX = 9  # IAPS uses 1-9

SINGLE_EMO = {"Am", "Aw", "C", "E", "A", "D", "F", "S"}
EMO_FULL = {"Am": "amusement", "Aw": "awe", "C": "contentment", "E": "excitement",
            "A": "anger", "D": "disgust", "F": "fear", "S": "sadness"}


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
        wcr = float("nan") if method == "cat_mean" else within_cat_macro(gt, arr, cats)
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
    iaps = pd.read_csv(IAPS_WITH_MK)
    # Dedup (Mikels combined had 3 duplicate iaps_ids from pos+neg overlap)
    iaps = iaps.drop_duplicates(subset=["image_path"]).reset_index(drop=True)
    preds = pd.read_csv(PREDS_IAPS)

    # Pivot predictions; join key is the IAPS numeric ID.
    # preds image_path Linux basename = "3053.jpg" → strip .jpg → 3053
    # iaps_real_with_mk has an integer IAPS column.
    def iaps_num_from_path(p):
        stem = os.path.basename(str(p).replace('\\', '/'))
        return int(stem.replace('.jpg', '').replace('.JPG', ''))
    preds["iaps_id"] = preds["image_path"].apply(iaps_num_from_path)
    v_pred = preds[preds.dim_name == "emotional valence"][["iaps_id", "gt", "pred_mean"]]\
        .rename(columns={"gt": "valence_gt", "pred_mean": "valence_pred"})
    a_pred = preds[preds.dim_name == "emotional arousal"][["iaps_id", "gt", "pred_mean"]]\
        .rename(columns={"gt": "arousal_gt", "pred_mean": "arousal_pred"})
    per_img = v_pred.merge(a_pred, on="iaps_id", how="inner")

    iaps["iaps_id"] = iaps["IAPS"].astype(int)
    iaps_meta = iaps[["iaps_id", "mk_category", "valence_class",
                      "valence_raw", "arousal_raw"]].copy()
    df = per_img.merge(iaps_meta, on="iaps_id", how="inner")
    print(f"[data] IAPS predictions merged: {len(df)} images with both dims")

    # Note: use Mikels published category (single-letter = CI-clean;
    # multi-letter = blended; U = undifferentiated). Do NOT re-assign.
    lab = df[df.mk_category.isin(SINGLE_EMO)].copy()
    lab["emotion_partition"] = lab["mk_category"].map(EMO_FULL)
    blended = df[df.mk_category.notna() &
                 ~df.mk_category.isin(SINGLE_EMO) &
                 (df.mk_category != "U")].copy()
    undiff = df[df.mk_category == "U"].copy()
    unlab = df[df.mk_category.isna()].copy()
    print(f"\n=== SELECTION AUDIT — CI-clean ({len(lab)}) / blended ({len(blended)}) "
          f"/ undiff ({len(undiff)}) / unlabeled ({len(unlab)}) ===")

    audit_rows = []
    for tag, sub in [("single_emotion", lab), ("blended", blended),
                     ("undifferentiated", undiff), ("unlabeled", unlab)]:
        for dim in ["valence", "arousal"]:
            gt = sub[f"{dim}_gt"].values
            pr = sub[f"{dim}_pred"].values
            audit_rows.append(dict(
                subset=tag, dim=dim, n=len(sub),
                gt_mean=round(float(np.mean(gt)),3) if len(gt) else float("nan"),
                gt_sd=round(float(np.std(gt, ddof=1)),3) if len(gt)>1 else float("nan"),
                mae=round(float(np.mean(np.abs(pr-gt))),3) if len(gt) else float("nan"),
                r=round(r_or_nan(gt, pr),3) if len(gt)>1 else float("nan"),
            ))
    audit_df = pd.DataFrame(audit_rows)
    print(audit_df.to_string(index=False))
    audit_df.to_csv(OUT_DIR / "selection_audit.csv", index=False)

    # Quadrant on GT (for reference / oracle upper bound)
    v_med = df["valence_gt"].median()
    a_med = df["arousal_gt"].median()
    lab["quadrant"] = lab.apply(
        lambda r: ("HV" if r["valence_gt"] >= v_med else "LV")
                 + "_" + ("HA" if r["arousal_gt"] >= a_med else "LA"), axis=1)

    # Coverage — report FOLD-LEVEL eligibility, not full-n.
    # With 5-fold CV, training fold n ≈ total × 4/5; the threshold applies
    # to training-fold counts, so we require total >= 30 * 5/4 = 37.5.
    print(f"\n=== Mikels coverage on CI-clean subset (n={len(lab)}) ===")
    ct = lab["emotion_partition"].value_counts()
    print(ct.to_string())
    fold_thresh = int(np.ceil(30 * 5 / 4))
    coverage = pd.DataFrame({
        "emotion": ct.index, "n_total": ct.values,
        "n_train_approx (4/5)": [int(n * 4 / 5) for n in ct.values],
        f"gets_per_cat_iso (n_total>={fold_thresh})": [n >= fold_thresh for n in ct.values],
    })
    coverage.to_csv(OUT_DIR / "coverage.csv", index=False)
    print(coverage.to_string(index=False))

    all_results = []
    for cat_col in ["quadrant", "emotion_partition"]:
        for dim in ["valence", "arousal"]:
            print(f"\n=== 5-FOLD CV: cat={cat_col}  dim={dim} on CI-clean subset ===")
            rows, unstable = cross_val_calibrate(lab, cat_col, dim, n_folds=5, seed=42, min_cat_n=30)
            for r in rows:
                r["subset"] = "labeled_ci_clean"
                all_results.append(r)
                print(f"  {r['method']:14s} overall_r={r['overall_r']:.3f}"
                      f" within_r={r['within_cat_r']:.3f} mae={r['mae']:.3f} n={r['n']}")
            if any(unstable):
                print(f"  unstable per-cat cells (fell back to global iso):",
                      sorted({(e[0], e[1]) for uf in unstable for e in uf}))

    res_df = pd.DataFrame(all_results)
    res_df.to_csv(OUT_DIR / "calibration_by_partition.csv", index=False)

    piv = res_df.pivot_table(index=["dim", "method"], columns="cat_col",
                              values="overall_r").round(3)
    print(f"\n=== SIDE-BY-SIDE overall_r ===")
    print(piv.to_string())

    piv_w = res_df.pivot_table(index=["dim", "method"], columns="cat_col",
                                values="within_cat_r").round(3)
    print(f"\n=== SIDE-BY-SIDE within_cat_r ===")
    print(piv_w.to_string())

    print(f"\n[DONE] outputs in {OUT_DIR}")


if __name__ == "__main__":
    main()
