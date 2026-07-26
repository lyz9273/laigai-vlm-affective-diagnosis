"""
Extend Phase 2.1/2.2 context-aware finding to IAPS and NAPS.

IAPS and NAPS lack discrete emotion labels, but valence × arousal forms
the 2D affective space used throughout the literature. Quantile-based
quadrants (HV-HA / HV-LA / LV-HA / LV-LA) serve as a coarse context key.

Questions:
  1. Does the same per-quadrant bias pattern exist?
  2. Does per-quadrant (oracle) calibration beat global calibration?
  3. Is the within-quadrant r collapse pattern reproducible?
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold


def assign_quadrant(v, a, v_med, a_med):
    """Returns quadrant name."""
    hv = v >= v_med
    ha = a >= a_med
    if hv and ha:
        return "HV_HA"
    if hv and not ha:
        return "HV_LA"
    if not hv and ha:
        return "LV_HA"
    return "LV_LA"


def ev(gt, pr):
    if len(gt) < 2:
        return {"r": float("nan"), "mae": float("nan"), "n": len(gt)}
    if gt.std() == 0 or pr.std() == 0:
        return {"r": float("nan"), "mae": float(np.mean(np.abs(pr - gt))), "n": len(gt)}
    return {"r": round(float(pearsonr(gt, pr)[0]), 4),
            "mae": round(float(np.mean(np.abs(pr - gt))), 4),
            "n": int(len(gt))}


def analyze_dataset(dataset: str, scale_max: int):
    pred_path = Path(f"/scr/user/lyz9273/LAI-GAI-vlm/results/phase1/{dataset}_zs/predictions.csv")
    df = pd.read_csv(pred_path)

    # Pivot: one row per image with both valence and arousal gt/pred
    # dim_name: emotional valence / emotional arousal
    v_df = df[df["dim_name"] == "emotional valence"][["image_path", "gt", "pred_mean"]].rename(
        columns={"gt": "v_gt", "pred_mean": "v_pred"})
    a_df = df[df["dim_name"] == "emotional arousal"][["image_path", "gt", "pred_mean"]].rename(
        columns={"gt": "a_gt", "pred_mean": "a_pred"})
    img = v_df.merge(a_df, on="image_path", how="inner")
    print(f"\n{'='*70}\n{dataset.upper()}: {len(img)} images with both dims\n{'='*70}")

    # Quadrant on GT
    v_med = img["v_gt"].median()
    a_med = img["a_gt"].median()
    print(f"  GT medians: valence={v_med:.3f}, arousal={a_med:.3f}")
    img["quadrant"] = img.apply(lambda r: assign_quadrant(r["v_gt"], r["a_gt"], v_med, a_med), axis=1)
    print(f"  Quadrant distribution:")
    print(img["quadrant"].value_counts().to_dict())

    # Per-quadrant bias
    print(f"\n  Per-quadrant bias & r (valence, arousal):")
    quad_rows = []
    for q, g in img.groupby("quadrant"):
        for dim, gt_c, pr_c in [("valence", "v_gt", "v_pred"), ("arousal", "a_gt", "a_pred")]:
            gt = g[gt_c].values
            pr = g[pr_c].values
            bias = float(np.mean(pr - gt))
            m = ev(gt, pr)
            quad_rows.append({"dataset": dataset, "quadrant": q, "dim": dim,
                              "n": len(g), "bias": round(bias, 4), **m})
            print(f"    {q} {dim:8s}: n={len(g):4d} bias={bias:+.3f} r={m['r']} mae={m['mae']}")

    # 5-fold CV: uncal / global_iso / quadrant_iso
    print(f"\n  5-fold CV calibration (uncal / global_iso / quadrant_iso):")
    cv_rows = []
    for dim, gt_c, pr_c in [("valence", "v_gt", "v_pred"), ("arousal", "a_gt", "a_pred")]:
        # shuffle + split
        idx = np.arange(len(img))
        np.random.RandomState(42).shuffle(idx)
        folds = np.array_split(idx, 5)

        per_fold = {m: {"r": [], "mae": []} for m in ["uncal", "global_iso", "quadrant_iso"]}
        for k in range(5):
            test_idx = folds[k]
            train_idx = np.concatenate([folds[j] for j in range(5) if j != k])
            train = img.iloc[train_idx]
            test = img.iloc[test_idx]

            gt_tr = train[gt_c].values
            pr_tr = train[pr_c].values
            gt_te = test[gt_c].values
            pr_te = test[pr_c].values

            # Uncal
            m = ev(gt_te, pr_te)
            per_fold["uncal"]["r"].append(m["r"])
            per_fold["uncal"]["mae"].append(m["mae"])

            # Global iso
            ir = IsotonicRegression(y_min=1, y_max=scale_max, out_of_bounds="clip")
            ir.fit(pr_tr, gt_tr)
            cal_g = ir.predict(pr_te)
            m = ev(gt_te, cal_g)
            per_fold["global_iso"]["r"].append(m["r"])
            per_fold["global_iso"]["mae"].append(m["mae"])

            # Quadrant iso (use train quadrant labels from train GT)
            cal_q = pr_te.copy()
            train_q = train["quadrant"].values
            test_q = test["quadrant"].values
            for q in np.unique(test_q):
                mask_tr = train_q == q
                if mask_tr.sum() < 5:
                    ir_q = ir
                else:
                    try:
                        ir_q = IsotonicRegression(y_min=1, y_max=scale_max, out_of_bounds="clip")
                        ir_q.fit(pr_tr[mask_tr], gt_tr[mask_tr])
                    except Exception:
                        ir_q = ir
                mask_te = test_q == q
                cal_q[mask_te] = ir_q.predict(pr_te[mask_te])
            cal_q = np.clip(cal_q, 1, scale_max)
            m = ev(gt_te, cal_q)
            per_fold["quadrant_iso"]["r"].append(m["r"])
            per_fold["quadrant_iso"]["mae"].append(m["mae"])

        for method, d in per_fold.items():
            rs = np.array([x for x in d["r"] if not np.isnan(x)])
            ms = np.array([x for x in d["mae"] if not np.isnan(x)])
            cv_rows.append({"dataset": dataset, "dim": dim, "method": method,
                            "r_mean": round(float(rs.mean()) if len(rs) else float("nan"), 4),
                            "r_std": round(float(rs.std()) if len(rs) else float("nan"), 4),
                            "mae_mean": round(float(ms.mean()) if len(ms) else float("nan"), 4),
                            "mae_std": round(float(ms.std()) if len(ms) else float("nan"), 4)})
        for method in ["uncal", "global_iso", "quadrant_iso"]:
            r = [x for x in cv_rows if x["method"] == method and x["dim"] == dim and x["dataset"] == dataset]
            if r:
                print(f"    {dim} {method:14s}: r={r[0]['r_mean']:.4f}±{r[0]['r_std']:.3f} "
                      f"mae={r[0]['mae_mean']:.4f}±{r[0]['mae_std']:.3f}")

    return quad_rows, cv_rows


def main():
    out = Path("/scr/user/lyz9273/LAI-GAI-vlm/results/phase2/quadrant_analysis")
    out.mkdir(parents=True, exist_ok=True)
    all_quad = []
    all_cv = []
    for ds, scale in [("iaps", 9), ("naps", 7)]:
        q, c = analyze_dataset(ds, scale)
        all_quad.extend(q); all_cv.extend(c)
    pd.DataFrame(all_quad).to_csv(out / "quadrant_bias.csv", index=False)
    pd.DataFrame(all_cv).to_csv(out / "quadrant_calibration_cv.csv", index=False)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
