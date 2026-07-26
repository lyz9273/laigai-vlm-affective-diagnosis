"""S6 calibration analysis on the held-out 367.

Two comparisons at once:

  (A) TRANSFER — fit per-category isotonic maps + per-category means on the
      480 subset, apply UNCHANGED to the 367 predictions. This is the true
      generalization test.

  (B) HELD-OUT CV — run 5-fold within-367 to test whether the mechanism
      (isotonic gain, category-mean recovery) reproduces on new images.

For every dimension × method we report overall r and within-category macro-r.

Category = `dominant_emotion` (argmax of 12 discrete-emotion columns), matching
the paper's §4.1/§4.3 definition.

Inputs:
  --pred480       results/phase1/laigai_zs/predictions.csv   (2880 rows)
  --pred367       results/heldout/<model>_heldout367/predictions.csv
  --output_dir    results/heldout/<model>_calibration/

Outputs:
  transfer_metrics.csv       (dim × method → overall_r, within_cat_r)
  heldout_cv_metrics.csv     (dim × method → r_mean±sd across 5 folds)
  category_maps.pkl          (per-cat isotonic maps fit on 480)
  calibrated_predictions.csv (per-row calibrated pred_mean, all 4 transfer variants)
"""
from __future__ import annotations
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.isotonic import IsotonicRegression


REPO = Path(__file__).resolve().parents[2]
DISCRETE = ["amusement", "awe", "anger", "attachment_love", "craving", "disgust",
            "excitement", "fear", "joy", "neutral", "nurturant_love", "sadness"]


def load_meta():
    """Return DataFrame with image_path + dominant_emotion (same rule as paper)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from preflight_manifest import load_full_laigai
    df = load_full_laigai()
    disc_cols = [f"{e}_mean" for e in DISCRETE]
    df["dominant_emotion"] = df[disc_cols].idxmax(axis=1).str.replace("_mean", "", regex=False)
    return df[["image_path", "dominant_emotion"]].drop_duplicates("image_path")


def within_cat_r(gt: np.ndarray, pr: np.ndarray, cats: np.ndarray, min_n=5) -> float:
    """Macro-averaged Pearson r within categories (paper's §4.1 metric)."""
    rs = []
    for c in np.unique(cats):
        m = cats == c
        if m.sum() < min_n:
            continue
        g, p = gt[m], pr[m]
        if g.std() == 0 or p.std() == 0:
            continue
        r, _ = pearsonr(g, p)
        if np.isfinite(r):
            rs.append(r)
    return float(np.mean(rs)) if rs else float("nan")


def overall_r(gt: np.ndarray, pr: np.ndarray) -> float:
    if len(gt) < 2 or gt.std() == 0 or pr.std() == 0:
        return float("nan")
    r, _ = pearsonr(gt, pr)
    return float(r)


def fit_maps(pr_tr, gt_tr, cats_tr, min_n=5, min_unique_pred=3):
    """Fit global + per-category isotonic maps + category means. Returns dict.

    stability: n >= min_n, distinct predictor values >= min_unique_pred,
    finite predictors + gt. Otherwise fall back to global iso.
    Also stores global_mean for the correct unseen-category cat_mean fallback.
    """
    maps = {}
    ir_global = IsotonicRegression(y_min=1, y_max=7, out_of_bounds="clip")
    ir_global.fit(pr_tr, gt_tr)
    maps["global_iso"] = ir_global
    maps["global_mean"] = float(np.mean(gt_tr))

    cat_iso, cat_mean_gt = {}, {}
    for c in np.unique(cats_tr):
        m = cats_tr == c
        cat_mean_gt[c] = float(gt_tr[m].mean())
        pr_c = pr_tr[m]; gt_c = gt_tr[m]
        n_uniq = int(np.unique(pr_c).size)
        finite = bool(np.all(np.isfinite(pr_c)) and np.all(np.isfinite(gt_c)))
        stable = (m.sum() >= min_n) and (n_uniq >= min_unique_pred) and finite
        if stable:
            ir = IsotonicRegression(y_min=1, y_max=7, out_of_bounds="clip")
            ir.fit(pr_c, gt_c)
            cat_iso[c] = ir
        else:
            cat_iso[c] = ir_global
    maps["cat_iso"] = cat_iso
    maps["cat_mean"] = cat_mean_gt
    return maps


def apply_maps(pr_te, cats_te, maps):
    """Apply a maps dict to test predictions. Returns 4 arrays (raw, global, catiso, catmean).

    unseen-category cat_mean fallback = train-set global mean.
    """
    raw = pr_te.copy()
    global_iso = np.clip(maps["global_iso"].predict(pr_te), 1, 7)
    cat_iso = pr_te.copy()
    cat_mean = np.zeros_like(pr_te, dtype=float)
    for c in np.unique(cats_te):
        m = cats_te == c
        ir = maps["cat_iso"].get(c, maps["global_iso"])
        cat_iso[m] = ir.predict(pr_te[m])
        cat_mean[m] = maps["cat_mean"].get(c, maps["global_mean"])
    cat_iso = np.clip(cat_iso, 1, 7)
    return raw, global_iso, cat_iso, cat_mean


def transfer_analysis(df480, df367, output_dir: Path):
    """Fit on 480, apply to 367. Return DataFrame with metrics and save maps + calibrated preds."""
    all_maps = {}
    per_row = []
    metrics = []
    for dim in sorted(df480["dim_name"].unique()):
        d480 = df480[df480["dim_name"] == dim].reset_index(drop=True)
        d367 = df367[df367["dim_name"] == dim].reset_index(drop=True)
        if len(d480) < 20 or len(d367) < 20:
            continue

        maps = fit_maps(d480["pred_mean"].values, d480["gt"].values,
                        d480["dominant_emotion"].values)
        all_maps[dim] = {
            "global_iso": maps["global_iso"],
            "cat_iso_keys": list(maps["cat_iso"].keys()),
            "cat_mean": maps["cat_mean"],
        }

        raw, gi, ci, cm = apply_maps(d367["pred_mean"].values,
                                     d367["dominant_emotion"].values, maps)
        gt = d367["gt"].values
        cats = d367["dominant_emotion"].values

        for method, arr in [("raw", raw), ("global_iso_transfer", gi),
                            ("cat_iso_transfer", ci), ("cat_mean_transfer", cm)]:
            # cat_mean has constant prediction within each category,
            # so within-category r is undefined. Report N/A rather than fold-noise.
            wcr = float("nan") if method == "cat_mean_transfer" else within_cat_r(gt, arr, cats)
            metrics.append(dict(
                dim=dim, method=method,
                overall_r=overall_r(gt, arr),
                within_cat_r=wcr,
                mae=float(np.mean(np.abs(arr - gt))),
                n=int(len(arr)),
            ))

        for i, path in enumerate(d367["image_path"].values):
            per_row.append(dict(
                image_path=path, dim_name=dim,
                gt=float(gt[i]),
                pred_raw=float(raw[i]),
                pred_global_iso_transfer=float(gi[i]),
                pred_cat_iso_transfer=float(ci[i]),
                pred_cat_mean_transfer=float(cm[i]),
                dominant_emotion=str(cats[i]),
            ))

    m_df = pd.DataFrame(metrics)
    m_df.to_csv(output_dir / "transfer_metrics.csv", index=False)
    pd.DataFrame(per_row).to_csv(output_dir / "calibrated_predictions.csv", index=False)
    with open(output_dir / "category_maps.pkl", "wb") as f:
        pickle.dump(all_maps, f)
    return m_df


def held_out_cv(df367, output_dir: Path, n_folds=5, seed=42):
    """5-fold CV on 367 predictions. Category-stratified fold assignment."""
    rows = []
    for dim in sorted(df367["dim_name"].unique()):
        d = df367[df367["dim_name"] == dim].reset_index(drop=True)
        if len(d) < 50:
            continue

        # Stratified fold assignment
        d = d.copy()
        d["fold"] = -1
        rng = np.random.RandomState(seed)
        for c, g in d.groupby("dominant_emotion"):
            idx = g.index.to_numpy()
            rng.shuffle(idx)
            for j, ii in enumerate(idx):
                d.loc[ii, "fold"] = j % n_folds

        # Pool fold predictions (pool → r, don't avg r's)
        pooled = {m: [] for m in ["raw", "global_iso", "cat_iso", "cat_mean"]}
        pooled_gt, pooled_cats = [], []

        for k in range(n_folds):
            tr = d[d["fold"] != k]
            te = d[d["fold"] == k]
            if len(tr) < 20 or len(te) < 5:
                continue
            maps = fit_maps(tr["pred_mean"].values, tr["gt"].values,
                            tr["dominant_emotion"].values)
            raw, gi, ci, cm = apply_maps(te["pred_mean"].values,
                                         te["dominant_emotion"].values, maps)
            pooled["raw"].extend(raw.tolist())
            pooled["global_iso"].extend(gi.tolist())
            pooled["cat_iso"].extend(ci.tolist())
            pooled["cat_mean"].extend(cm.tolist())
            pooled_gt.extend(te["gt"].values.tolist())
            pooled_cats.extend(te["dominant_emotion"].values.tolist())

        gt = np.array(pooled_gt); cats = np.array(pooled_cats)
        for method, vals in pooled.items():
            arr = np.array(vals)
            wcr = float("nan") if method == "cat_mean" else within_cat_r(gt, arr, cats)
            rows.append(dict(
                dim=dim, method=f"{method}_cv",
                overall_r=overall_r(gt, arr),
                within_cat_r=wcr,
                mae=float(np.mean(np.abs(arr - gt))),
                n=int(len(arr)),
            ))

    cv_df = pd.DataFrame(rows)
    cv_df.to_csv(output_dir / "heldout_cv_metrics.csv", index=False)
    return cv_df


def print_table(m_df: pd.DataFrame, title: str):
    print(f"\n=== {title} ===")
    for dim in sorted(m_df["dim"].unique()):
        g = m_df[m_df["dim"] == dim]
        print(f"\n  {dim}:")
        for _, r in g.iterrows():
            print(f"    {r['method']:26s} overall_r={r['overall_r']:.3f}"
                  f" within_r={r['within_cat_r']:.3f} mae={r['mae']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred480", default=str(REPO / "results/phase1/laigai_zs/predictions.csv"))
    ap.add_argument("--pred367", required=True,
                    help="held-out predictions.csv from InternVL or Qwen job")
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Join meta (dominant_emotion) into both predictions
    meta = load_meta()
    df480 = pd.read_csv(args.pred480).merge(meta, on="image_path", how="inner")
    df367 = pd.read_csv(args.pred367).merge(meta, on="image_path", how="inner")
    print(f"[data] 480 subset: {len(df480)} rows ({df480['image_path'].nunique()} img)")
    print(f"[data] 367 subset: {len(df367)} rows ({df367['image_path'].nunique()} img)")

    # (A) TRANSFER — fit 480, apply 367
    t_df = transfer_analysis(df480, df367, out_dir)
    print_table(t_df, "TRANSFER: fit=480 apply=367")

    # (B) HELD-OUT CV
    cv_df = held_out_cv(df367, out_dir)
    print_table(cv_df, "HELD-OUT 5-FOLD CV on 367")

    print(f"\n[DONE] outputs in {out_dir}")


if __name__ == "__main__":
    main()
