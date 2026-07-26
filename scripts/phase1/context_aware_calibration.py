"""
Phase 1.2 extension: Context-aware calibration.

Uses LAI-GAI dominant_emotion (from Phase 2.1) as a stratification key —
fit per-category isotonic/platt calibrators, compare to global calibration.

Hypothesis: since Phase 2.1 showed bias is strongly category-dependent
(e.g. excitement → aroused bias +3.47, anger → positive +2.09), a single
global calibrator averages out category-specific miscalibration. A
category-aware calibrator should beat the global one.

Protocol: 50/50 within-category split → fit on train half → eval on test
half → compare per-category local cal vs global cal fitted on all train.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression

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


def ev(gt, pr):
    if len(gt) < 2:
        return {"r": float("nan"), "mae": float("nan"), "n": len(gt)}
    r = float(pearsonr(gt, pr)[0]) if gt.std() > 0 and pr.std() > 0 else float("nan")
    return {"r": round(r, 4), "mae": round(float(np.mean(np.abs(pr - gt))), 4), "n": int(len(gt))}


def main(args):
    pred = pd.read_csv(Path(args.pred_dir) / "predictions.csv")
    meta = load_meta(args.splits_dir)
    df = pred.merge(meta, on="image_path", how="inner")
    print(f"Joined: {len(df)} preds across {df['dominant_emotion'].nunique()} categories")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    np.random.seed(42)
    # Stratified 50/50 split per (dim, category) to ensure each test set has category coverage
    df["split"] = ""
    for (dim, cat), g in df.groupby(["dim_name", "dominant_emotion"]):
        idx = g.index.to_numpy()
        np.random.shuffle(idx)
        mid = len(idx) // 2
        df.loc[idx[:mid], "split"] = "train"
        df.loc[idx[mid:], "split"] = "test"

    results = []
    for dim in df["dim_name"].unique():
        d = df[df["dim_name"] == dim]
        train = d[d["split"] == "train"]
        test = d[d["split"] == "test"]
        if len(train) < 30 or len(test) < 30:
            continue

        gt_tr, pr_tr = train["gt"].values, train["pred_mean"].values
        gt_te, pr_te = test["gt"].values, test["pred_mean"].values

        # ── Global uncalibrated ──
        base = ev(gt_te, pr_te)

        # ── Global Platt ──
        lr = LinearRegression().fit(pr_tr.reshape(-1, 1), gt_tr)
        cal_g_platt = np.clip(lr.predict(pr_te.reshape(-1, 1)), 1, 7)
        g_platt = ev(gt_te, cal_g_platt)

        # ── Global Isotonic ──
        ir = IsotonicRegression(y_min=1, y_max=7, out_of_bounds="clip")
        ir.fit(pr_tr, gt_tr)
        cal_g_iso = ir.predict(pr_te)
        g_iso = ev(gt_te, cal_g_iso)

        # ── Context-aware Platt (per-category) ──
        cal_ctx_platt = pr_te.copy()
        cal_ctx_iso = pr_te.copy()
        test_cats = test["dominant_emotion"].values
        for cat in np.unique(test_cats):
            mask_tr = train["dominant_emotion"].values == cat
            if mask_tr.sum() < 5:
                # fallback to global if too few
                lr_c = lr
                ir_c = ir
            else:
                lr_c = LinearRegression().fit(pr_tr[mask_tr].reshape(-1, 1), gt_tr[mask_tr])
                try:
                    ir_c = IsotonicRegression(y_min=1, y_max=7, out_of_bounds="clip")
                    ir_c.fit(pr_tr[mask_tr], gt_tr[mask_tr])
                except Exception:
                    ir_c = ir
            mask_te = test_cats == cat
            if mask_te.sum() > 0:
                cal_ctx_platt[mask_te] = lr_c.predict(pr_te[mask_te].reshape(-1, 1))
                cal_ctx_iso[mask_te] = ir_c.predict(pr_te[mask_te])

        cal_ctx_platt = np.clip(cal_ctx_platt, 1, 7)
        cal_ctx_iso = np.clip(cal_ctx_iso, 1, 7)
        ctx_platt = ev(gt_te, cal_ctx_platt)
        ctx_iso = ev(gt_te, cal_ctx_iso)

        for method, r in [("uncalibrated", base), ("global_platt", g_platt),
                          ("global_iso", g_iso), ("context_platt", ctx_platt),
                          ("context_iso", ctx_iso)]:
            results.append({"dim": dim, "method": method, **r})

        print(f"\n  {dim}:")
        print(f"    uncal:         r={base['r']:.4f} mae={base['mae']:.4f}")
        print(f"    global_platt:  r={g_platt['r']:.4f} mae={g_platt['mae']:.4f}")
        print(f"    global_iso:    r={g_iso['r']:.4f} mae={g_iso['mae']:.4f}")
        print(f"    context_platt: r={ctx_platt['r']:.4f} mae={ctx_platt['mae']:.4f}  "
              f"(Δ vs global_platt: mae {ctx_platt['mae']-g_platt['mae']:+.4f})")
        print(f"    context_iso:   r={ctx_iso['r']:.4f} mae={ctx_iso['mae']:.4f}  "
              f"(Δ vs global_iso: mae {ctx_iso['mae']-g_iso['mae']:+.4f})")

    pd.DataFrame(results).to_csv(out / "context_calibration.csv", index=False)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pred_dir", default="results/phase1/laigai_zs")
    p.add_argument("--splits_dir", default="data/splits/laigai")
    p.add_argument("--output_dir", default="results/phase1/context_calibration")
    args = p.parse_args()
    main(args)
