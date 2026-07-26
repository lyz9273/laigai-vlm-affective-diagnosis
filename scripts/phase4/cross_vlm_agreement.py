"""Quick-win #1: Are InternVL3.5 and Qwen2-VL making the *same* per-image
mistakes on LAI-GAI, or independent ones? Correlated errors → genuine
model-class pathology; independent errors → each model has its own bug
that merely *surfaces* as within-cat collapse.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr, kendalltau

ROOT = Path("/scr/user/lyz9273/LAI-GAI-vlm")

iv = pd.read_csv(ROOT / "results/phase1/laigai_zs/predictions.csv")
qw = pd.read_csv(ROOT / "results/phase4/qwen2vl_laigai/predictions.csv")
dims = ["positive", "negative", "calm", "aroused", "motivated to approach", "motivated to avoid"]

# Attach dominant emotion for within-cat analysis
DISCRETE = ["amusement", "awe", "anger", "attachment_love", "craving", "disgust",
            "excitement", "fear", "joy", "neutral", "nurturant_love", "sadness"]
splits = pd.concat([pd.read_csv(ROOT / f"data/splits/laigai/{s}.csv") for s in ("train","val","test")
                    if (ROOT / f"data/splits/laigai/{s}.csv").exists()]).drop_duplicates("image_path")
splits["dominant"] = splits[[f"{e}_mean" for e in DISCRETE]].idxmax(axis=1).str.replace("_mean","",regex=False)
iv = iv.merge(splits[["image_path","dominant"]], on="image_path")
qw = qw.merge(splits[["image_path","dominant"]], on="image_path")

rows = []
within_rows = []
for d in dims:
    a = iv[iv["dim_name"] == d][["image_path","dominant","gt","pred_mean","signed_error"]].rename(
        columns={"pred_mean":"iv_pred","signed_error":"iv_err"})
    b = qw[qw["dim_name"] == d][["image_path","pred_mean","signed_error"]].rename(
        columns={"pred_mean":"qw_pred","signed_error":"qw_err"})
    m = a.merge(b, on="image_path", how="inner")
    if len(m) < 5:
        continue
    # Per-image signed error correlation
    r_err = pearsonr(m["iv_err"], m["qw_err"])[0]
    # Per-image prediction rank agreement
    rho_pred = spearmanr(m["iv_pred"], m["qw_pred"]).correlation
    tau_pred = kendalltau(m["iv_pred"], m["qw_pred"]).correlation
    # Each model vs gt: for reference
    rho_iv_gt = spearmanr(m["iv_pred"], m["gt"]).correlation
    rho_qw_gt = spearmanr(m["qw_pred"], m["gt"]).correlation
    rows.append({
        "dim": d, "n": len(m),
        "err_pearson": round(r_err, 3),
        "pred_spearman": round(rho_pred, 3),
        "pred_kendall": round(tau_pred, 3),
        "iv_vs_gt_spearman": round(rho_iv_gt, 3),
        "qw_vs_gt_spearman": round(rho_qw_gt, 3),
    })
    # Within-dominant-emotion correlation of errors
    wr = []
    for cat, g in m.groupby("dominant"):
        if len(g) < 5 or g["iv_err"].std() == 0 or g["qw_err"].std() == 0:
            continue
        wr.append(pearsonr(g["iv_err"], g["qw_err"])[0])
    wr_mean = float(np.mean(wr)) if wr else float("nan")
    within_rows.append({"dim": d, "n_cats": len(wr), "within_cat_err_pearson": round(wr_mean, 3)})

out = pd.DataFrame(rows)
wout = pd.DataFrame(within_rows)
out.to_csv(ROOT / "results/phase4/cross_vlm_agreement.csv", index=False)
wout.to_csv(ROOT / "results/phase4/cross_vlm_within_cat_err.csv", index=False)

print("=== Cross-VLM per-image agreement (LAI-GAI 480 imgs) ===")
print(out.to_string(index=False))
print()
print("=== Within-dominant-emotion error correlation ===")
print(wout.to_string(index=False))
print()
mean_err = out["err_pearson"].mean()
mean_pred = out["pred_spearman"].mean()
print(f"\nMean per-image error Pearson: {mean_err:.3f}")
print(f"Mean per-image prediction Spearman: {mean_pred:.3f}")
if mean_err > 0.3:
    print("→ STRONG cross-VLM error correlation: two independently-trained VLMs")
    print("  make the same per-image mistakes. Supports 'VLM class-level pathology'.")
elif mean_err > 0.15:
    print("→ MODERATE cross-VLM error correlation: partially shared failure modes.")
else:
    print("→ WEAK cross-VLM error correlation: surface-similar symptoms,")
    print("  likely driven by different underlying causes.")
