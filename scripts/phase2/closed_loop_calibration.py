"""
Closed-loop context-aware calibration.

Phase 1.2-extension trained per-category isotonic using ORACLE dominant_emotion.
Realistic deployment does not know the category. Here we train per-category
calibrators on training-fold oracle labels, then at test time apply the
calibrator indexed by the VLM-PREDICTED emotion (Phase 2.3, 64.8% top-1).

Reports 5-fold CV mean±std for uncal / global_iso / context_iso_oracle /
context_iso_predicted on LAI-GAI.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.isotonic import IsotonicRegression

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


def load_predicted_emotion(path):
    df = pd.read_csv(path)
    return df[["image_path", "predicted_emotion"]]


def eval_metrics(gt, pr):
    if len(gt) < 2 or gt.std() == 0 or pr.std() == 0:
        return float("nan"), float("nan")
    return float(pearsonr(gt, pr)[0]), float(np.mean(np.abs(pr - gt)))


def fit_isotonic(x, y):
    ir = IsotonicRegression(y_min=1, y_max=7, out_of_bounds="clip")
    ir.fit(x, y)
    return ir


def apply_per_category(pr_te, cats_te, cat_calibrators, fallback_ir):
    out = pr_te.copy()
    for cat in np.unique(cats_te):
        mask = cats_te == cat
        ir_c = cat_calibrators.get(cat, fallback_ir)
        out[mask] = ir_c.predict(pr_te[mask])
    return np.clip(out, 1, 7)


def main():
    pred = pd.read_csv("/scr/user/lyz9273/LAI-GAI-vlm/results/phase1/laigai_zs/predictions.csv")
    oracle = load_meta("/scr/user/lyz9273/LAI-GAI-vlm/data/splits/laigai")
    predicted = load_predicted_emotion(
        "/scr/user/lyz9273/LAI-GAI-vlm/results/phase2/emotion_classification/emotion_classification.csv"
    )

    df = pred.merge(oracle, on="image_path", how="inner").merge(predicted, on="image_path", how="inner")
    out_dir = Path("/scr/user/lyz9273/LAI-GAI-vlm/results/phase2/closed_loop_calibration")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Classification accuracy sanity check (on overlap)
    acc = (df.drop_duplicates("image_path")["dominant_emotion"]
           == df.drop_duplicates("image_path")["predicted_emotion"]).mean()
    print(f"Emotion classifier top-1 accuracy on overlap: {acc:.4f}")

    n_folds = 5
    rows = []
    methods = ["uncal", "global_iso", "context_iso_oracle", "context_iso_predicted"]

    for dim in df["dim_name"].unique():
        d = df[df["dim_name"] == dim].reset_index(drop=True)
        if len(d) < 50:
            continue

        # Stratify folds by oracle dominant_emotion (same protocol as Phase 1.2-ext CV)
        d["fold"] = -1
        rng = np.random.RandomState(42)
        for cat, g in d.groupby("dominant_emotion"):
            idx = g.index.to_numpy()
            rng.shuffle(idx)
            for j, ii in enumerate(idx):
                d.loc[ii, "fold"] = j % n_folds

        per_r = {m: [] for m in methods}
        per_m = {m: [] for m in methods}

        for k in range(n_folds):
            tr = d[d["fold"] != k]
            te = d[d["fold"] == k]
            if len(tr) < 20 or len(te) < 5:
                continue

            gt_tr, pr_tr = tr["gt"].values, tr["pred_mean"].values
            gt_te, pr_te = te["gt"].values, te["pred_mean"].values
            oracle_te = te["dominant_emotion"].values
            predicted_te = te["predicted_emotion"].values

            # Uncalibrated
            r, m = eval_metrics(gt_te, pr_te)
            per_r["uncal"].append(r); per_m["uncal"].append(m)

            # Global iso
            ir_global = fit_isotonic(pr_tr, gt_tr)
            r, m = eval_metrics(gt_te, np.clip(ir_global.predict(pr_te), 1, 7))
            per_r["global_iso"].append(r); per_m["global_iso"].append(m)

            # Fit per-category calibrators on train oracle labels
            cat_calibrators = {}
            for cat, sub in tr.groupby("dominant_emotion"):
                if len(sub) < 5:
                    continue
                try:
                    cat_calibrators[cat] = fit_isotonic(sub["pred_mean"].values, sub["gt"].values)
                except Exception:
                    pass

            # Context iso oracle: use true test-time emotion
            cal_oracle = apply_per_category(pr_te, oracle_te, cat_calibrators, ir_global)
            r, m = eval_metrics(gt_te, cal_oracle)
            per_r["context_iso_oracle"].append(r); per_m["context_iso_oracle"].append(m)

            # Context iso predicted: use VLM-classified test-time emotion
            cal_pred = apply_per_category(pr_te, predicted_te, cat_calibrators, ir_global)
            r, m = eval_metrics(gt_te, cal_pred)
            per_r["context_iso_predicted"].append(r); per_m["context_iso_predicted"].append(m)

        for method in methods:
            rs = np.array(per_r[method], dtype=float)
            ms = np.array(per_m[method], dtype=float)
            rows.append({
                "dim": dim, "method": method,
                "r_mean": round(float(np.nanmean(rs)), 4),
                "r_std": round(float(np.nanstd(rs)), 4),
                "mae_mean": round(float(np.nanmean(ms)), 4),
                "mae_std": round(float(np.nanstd(ms)), 4),
                "n_folds": int(np.sum(~np.isnan(rs))),
            })

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "closed_loop_cv.csv", index=False)

    print("=" * 92)
    print("CLOSED-LOOP 5-FOLD CV (LAI-GAI)")
    print("=" * 92)
    for dim in res["dim"].unique():
        g = res[res["dim"] == dim]
        u = g[g["method"] == "uncal"].iloc[0]
        gi = g[g["method"] == "global_iso"].iloc[0]
        co = g[g["method"] == "context_iso_oracle"].iloc[0]
        cp = g[g["method"] == "context_iso_predicted"].iloc[0]
        print(f"\n  {dim}:")
        print(f"    uncal:        r={u['r_mean']:.4f}±{u['r_std']:.3f}  mae={u['mae_mean']:.4f}")
        print(f"    global_iso:   r={gi['r_mean']:.4f}±{gi['r_std']:.3f}  mae={gi['mae_mean']:.4f}")
        print(f"    ctx_oracle:   r={co['r_mean']:.4f}±{co['r_std']:.3f}  mae={co['mae_mean']:.4f}  "
              f"(Δr vs global: {co['r_mean']-gi['r_mean']:+.4f})")
        print(f"    ctx_predict:  r={cp['r_mean']:.4f}±{cp['r_std']:.3f}  mae={cp['mae_mean']:.4f}  "
              f"(Δr vs global: {cp['r_mean']-gi['r_mean']:+.4f}, gap to oracle: {cp['r_mean']-co['r_mean']:+.4f})")

    print(f"\nSaved: {out_dir / 'closed_loop_cv.csv'}")


if __name__ == "__main__":
    main()
