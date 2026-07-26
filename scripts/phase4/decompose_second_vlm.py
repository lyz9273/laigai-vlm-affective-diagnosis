"""Phase 4 post-processing: decompose Qwen2-VL predictions to test whether
the within-category collapse + cat-mean baseline pattern replicates.

Run this after qwen2vl_diagnosis.py finishes. Expected ~30 seconds CPU.

Produces:
  - results/phase4/qwen2vl_within_vs_overall.csv — the Table 2 equivalent for Qwen2-VL
  - Compared to InternVL3.5 in results/phase2/within_vs_overall_3seed.csv

Decision rule:
  If Qwen2-VL shows:
    (a) Within-category collapse (overall >> within-cat)
    (b) Cat-mean baseline recovers most of any per-category calibration gain
    (c) ctx-iso marginal ≤ +0.05 on average
  Then the paper's diagnosis generalizes and should be retitled "property of
  current open VLMs" rather than "InternVL3.5-8B has this pathology".

If Qwen2-VL shows NO within-category collapse, the paper's framing narrows to
InternVL3.5 specifically, which is a weaker contribution.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.isotonic import IsotonicRegression
import warnings
warnings.filterwarnings("ignore")

DISCRETE = ["amusement", "awe", "anger", "attachment_love", "craving", "disgust",
            "excitement", "fear", "joy", "neutral", "nurturant_love", "sadness"]


def load_qwen_preds():
    return pd.read_csv("/scr/user/lyz9273/LAI-GAI-vlm/results/phase4/qwen2vl_laigai/predictions.csv")


def attach_dominant_emotion(preds):
    parts = []
    for s in ("train", "val", "test"):
        p = Path("/scr/user/lyz9273/LAI-GAI-vlm/data/splits/laigai") / f"{s}.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
    splits = pd.concat(parts).drop_duplicates("image_path")
    disc_cols = [f"{e}_mean" for e in DISCRETE]
    splits["dominant_emotion"] = splits[disc_cols].idxmax(axis=1).str.replace("_mean", "", regex=False)
    return preds.merge(splits[["image_path", "dominant_emotion"]], on="image_path", how="inner")


def fit_ctx_iso(tr, te):
    out = te["pred_mean"].values.astype(float).copy()
    g_ir = IsotonicRegression(y_min=1, y_max=7, out_of_bounds="clip")
    g_ir.fit(tr["pred_mean"].values, tr["gt"].values)
    for cat in te["dominant_emotion"].unique():
        tr_c = tr[tr["dominant_emotion"] == cat]
        m = (te["dominant_emotion"] == cat).values
        if len(tr_c) < 5:
            out[m] = g_ir.predict(te[m]["pred_mean"].values)
        else:
            ir = IsotonicRegression(y_min=1, y_max=7, out_of_bounds="clip")
            ir.fit(tr_c["pred_mean"].values, tr_c["gt"].values)
            out[m] = ir.predict(te[m]["pred_mean"].values)
    return np.clip(out, 1, 7)


def fit_cat_mean(tr, te):
    out = np.zeros(len(te))
    g_mean = tr["gt"].mean()
    for cat in te["dominant_emotion"].unique():
        tr_c = tr[tr["dominant_emotion"] == cat]
        m = (te["dominant_emotion"] == cat).values
        if len(tr_c) < 5:
            out[m] = g_mean
        else:
            out[m] = tr_c["gt"].mean()
    return np.clip(out, 1, 7)


def cv5(d, fn, seed):
    rng = np.random.RandomState(seed)
    d = d.copy()
    d["fold"] = -1
    for cat, g in d.groupby("dominant_emotion"):
        idx = g.index.to_numpy()
        rng.shuffle(idx)
        for j, ii in enumerate(idx):
            d.loc[ii, "fold"] = j % 5
    rs = []
    for k in range(5):
        tr = d[d["fold"] != k]
        te = d[d["fold"] == k]
        cal = fn(tr, te)
        if cal.std() > 0:
            rs.append(pearsonr(te["gt"].values, cal)[0])
    return float(np.mean(rs))


def main():
    preds = load_qwen_preds()
    df = attach_dominant_emotion(preds)
    print(f"Qwen2-VL predictions: {len(df)} rows, {df['image_path'].nunique()} unique images")

    rows = []
    for dim in ["positive", "negative", "calm", "aroused", "motivated to approach", "motivated to avoid"]:
        d = df[df["dim_name"] == dim].reset_index(drop=True)
        if len(d) == 0:
            continue
        r_un = pearsonr(d["gt"].values, d["pred_mean"].values)[0]

        # Within-category r (raw)
        within = []
        for cat in d["dominant_emotion"].unique():
            sub = d[d["dominant_emotion"] == cat]
            if len(sub) < 5 or sub["gt"].std() == 0 or sub["pred_mean"].std() == 0:
                continue
            within.append(pearsonr(sub["gt"].values, sub["pred_mean"].values)[0])
        wc_mean = float(np.mean(within)) if within else float("nan")

        # 3-seed CV for cat-mean and ctx-iso
        cm_seeds = [cv5(d, fit_cat_mean, seed) for seed in [42, 7, 100]]
        iso_seeds = [cv5(d, fit_ctx_iso, seed) for seed in [42, 7, 100]]

        rows.append({
            "dim": dim,
            "n": len(d),
            "overall_uncal_r": round(r_un, 3),
            "within_cat_r_mean": round(wc_mean, 3),
            "within_cat_drop": round(wc_mean - r_un, 3),
            "cat_mean_r_cv": round(float(np.mean(cm_seeds)), 3),
            "ctx_iso_r_cv": round(float(np.mean(iso_seeds)), 3),
            "ctx_iso_marginal": round(float(np.mean(iso_seeds)) - float(np.mean(cm_seeds)), 3),
        })

    out = pd.DataFrame(rows)
    out.to_csv("/scr/user/lyz9273/LAI-GAI-vlm/results/phase4/qwen2vl_within_vs_overall.csv", index=False)
    print("\n=== Qwen2-VL diagnosis ===")
    print(out.to_string(index=False))

    # Compare to InternVL3.5 from phase2
    print("\n=== Pattern replication check ===")
    internvl = {
        "positive": {"within": 0.527, "cat_mean_marginal": 0.010},
        "negative": {"within": 0.525, "cat_mean_marginal": 0.015},
        "calm": {"within": 0.644, "cat_mean_marginal": 0.057},
        "aroused": {"within": 0.215, "cat_mean_marginal": 0.029},
        "motivated to approach": {"within": 0.367, "cat_mean_marginal": 0.009},
        "motivated to avoid": {"within": 0.458, "cat_mean_marginal": 0.011},
    }
    for _, r in out.iterrows():
        iv = internvl.get(r["dim"], {})
        print(f"  {r['dim']}: qwen within={r['within_cat_r_mean']:.3f} vs internvl {iv.get('within','?')}, "
              f"qwen marginal={r['ctx_iso_marginal']:.3f} vs internvl {iv.get('cat_mean_marginal','?')}")

    print("\n=== Decision ===")
    mean_drop = out["within_cat_drop"].mean()
    mean_marginal = out["ctx_iso_marginal"].mean()
    if mean_drop < -0.1 and mean_marginal < 0.05:
        print("✓ Within-category collapse REPLICATES on Qwen2-VL (mean drop < -0.1)")
        print(f"  Mean within-cat drop: {mean_drop:.3f}")
        print(f"  Mean ctx-iso marginal over cat-mean: {mean_marginal:.3f}")
        print("  Paper's diagnosis generalizes. Move framing from 'InternVL3.5 has X' to 'current open VLMs have X'.")
    else:
        print(f"  Mean within-cat drop: {mean_drop:.3f}")
        print(f"  Mean ctx-iso marginal: {mean_marginal:.3f}")
        print("  Pattern NOT clearly replicated. Paper framing should narrow to InternVL3.5-specific.")

    # IAPS/NAPS use valence-arousal quadrant (median split on GT) instead of
    # dominant emotion. Same decomposition: within-cat drop + cat-mean vs ctx-iso.
    for ds, scale in [("iaps", 9), ("naps", 7)]:
        analyze_iaps_naps(ds, scale)


def analyze_iaps_naps(dataset, scale):
    pred_path = Path(f"/scr/user/lyz9273/LAI-GAI-vlm/results/phase4/qwen2vl_{dataset}/predictions.csv")
    if not pred_path.exists():
        print(f"\n[{dataset.upper()}] predictions missing, skip.")
        return
    df = pd.read_csv(pred_path)
    v = df[df["dim_name"] == "emotional valence"][["image_path", "gt", "pred_mean"]].rename(
        columns={"gt": "v_gt", "pred_mean": "v_pred"})
    a = df[df["dim_name"] == "emotional arousal"][["image_path", "gt", "pred_mean"]].rename(
        columns={"gt": "a_gt", "pred_mean": "a_pred"})
    img = v.merge(a, on="image_path", how="inner")
    v_med = img["v_gt"].median()
    a_med = img["a_gt"].median()
    img["quadrant"] = img.apply(
        lambda r: ("HV" if r["v_gt"] >= v_med else "LV") + "_" + ("HA" if r["a_gt"] >= a_med else "LA"),
        axis=1,
    )

    print(f"\n=== Qwen2-VL {dataset.upper()} diagnosis (quadrant-based, scale 1-{scale}) ===")
    print(f"  N={len(img)}, quadrants={img['quadrant'].value_counts().to_dict()}")
    rows = []
    for dim, gt_c, pr_c in [("valence", "v_gt", "v_pred"), ("arousal", "a_gt", "a_pred")]:
        r_un = pearsonr(img[gt_c].values, img[pr_c].values)[0]
        within = []
        for q, g in img.groupby("quadrant"):
            if len(g) < 5 or g[gt_c].std() == 0 or g[pr_c].std() == 0:
                continue
            within.append(pearsonr(g[gt_c].values, g[pr_c].values)[0])
        wc = float(np.mean(within)) if within else float("nan")

        # CV-5 cat-mean and ctx-iso on quadrant
        idx = np.arange(len(img))
        np.random.RandomState(42).shuffle(idx)
        folds = np.array_split(idx, 5)
        cm_rs, iso_rs = [], []
        for k in range(5):
            te_i = folds[k]
            tr_i = np.concatenate([folds[j] for j in range(5) if j != k])
            tr, te = img.iloc[tr_i], img.iloc[te_i]

            # cat-mean
            cm = np.zeros(len(te))
            g_mean = tr[gt_c].mean()
            for q in te["quadrant"].unique():
                trq = tr[tr["quadrant"] == q]
                m = (te["quadrant"] == q).values
                cm[m] = trq[gt_c].mean() if len(trq) >= 5 else g_mean
            if cm.std() > 0:
                cm_rs.append(pearsonr(te[gt_c].values, cm)[0])

            # ctx-iso
            g_ir = IsotonicRegression(y_min=1, y_max=scale, out_of_bounds="clip")
            g_ir.fit(tr[pr_c].values, tr[gt_c].values)
            iso = te[pr_c].values.astype(float).copy()
            for q in te["quadrant"].unique():
                trq = tr[tr["quadrant"] == q]
                m = (te["quadrant"] == q).values
                if len(trq) < 5:
                    iso[m] = g_ir.predict(te[m][pr_c].values)
                else:
                    ir = IsotonicRegression(y_min=1, y_max=scale, out_of_bounds="clip")
                    ir.fit(trq[pr_c].values, trq[gt_c].values)
                    iso[m] = ir.predict(te[m][pr_c].values)
            iso = np.clip(iso, 1, scale)
            if iso.std() > 0:
                iso_rs.append(pearsonr(te[gt_c].values, iso)[0])

        cm_r = float(np.mean(cm_rs)) if cm_rs else float("nan")
        iso_r = float(np.mean(iso_rs)) if iso_rs else float("nan")
        rows.append({
            "dataset": dataset, "dim": dim, "n": len(img),
            "overall_uncal_r": round(r_un, 3),
            "within_quad_r_mean": round(wc, 3),
            "within_quad_drop": round(wc - r_un, 3),
            "cat_mean_r_cv": round(cm_r, 3),
            "ctx_iso_r_cv": round(iso_r, 3),
            "ctx_iso_marginal": round(iso_r - cm_r, 3),
        })
    out_df = pd.DataFrame(rows)
    out_df.to_csv(f"/scr/user/lyz9273/LAI-GAI-vlm/results/phase4/qwen2vl_{dataset}_within_vs_overall.csv", index=False)
    print(out_df.to_string(index=False))
    mean_drop = out_df["within_quad_drop"].mean()
    mean_marginal = out_df["ctx_iso_marginal"].mean()
    verdict = "REPLICATES" if (mean_drop < -0.1 and mean_marginal < 0.05) else "NOT clearly replicated"
    print(f"  => {dataset.upper()}: within-drop mean={mean_drop:.3f}, ctx-iso marginal={mean_marginal:.3f} → {verdict}")


if __name__ == "__main__":
    main()
