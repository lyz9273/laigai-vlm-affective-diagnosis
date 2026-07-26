"""Analyze the n=50 arousal replication and decide which C5 phrasing to use.

Inputs:
  results/phase1/laigai_zs_aroused_n50/predictions.csv   (n=50, this run)
  results/phase1/laigai_zs/predictions.csv               (n=5, original)

Outputs:
  results/phase1/laigai_zs_aroused_n50/c5_summary.json
  Prints the recommended C5 sentence.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path("/scr/user/lyz9273/LAI-GAI-vlm/results/phase1")
N50 = ROOT / "laigai_zs_aroused_n50" / "predictions.csv"
N5  = ROOT / "laigai_zs" / "predictions.csv"
OUT = ROOT / "laigai_zs_aroused_n50" / "c5_summary.json"

NOWICKI_R = 0.56  # [8] Table III, InternVL-3.5-8B arousal, n=50, T=.5


def stats(df, dim="aroused"):
    d = df[df["dim_name"] == dim].dropna(subset=["gt", "pred_mean"])
    r, p_r = pearsonr(d["gt"], d["pred_mean"])
    rho, p_rho = spearmanr(d["gt"], d["pred_mean"])
    return {
        "n_images": int(len(d)),
        "pearson_r": float(r),
        "pearson_p": float(p_r),
        "spearman_rho": float(rho),
        "spearman_p": float(p_rho),
        "pred_mean_mean": float(d["pred_mean"].mean()),
        "pred_mean_std":  float(d["pred_mean"].std()),
        "gt_mean":        float(d["gt"].mean()),
        "gt_std":         float(d["gt"].std()),
    }


def main():
    df50 = pd.read_csv(N50)
    df5  = pd.read_csv(N5)

    s50 = stats(df50, "aroused")
    s5  = stats(df5,  "aroused")

    delta_vs_ours = s50["pearson_r"] - s5["pearson_r"]
    delta_vs_now  = s50["pearson_r"] - NOWICKI_R

    # Decide phrasing bucket
    r50 = s50["pearson_r"]
    if 0.55 <= r50 <= 0.58:
        bucket = "A_verified_sampling"
        sentence = (
            f" For InternVL-3.5-8B arousal, [8] reports r=.{int(round(NOWICKI_R*100))} using n=50 at T=.5. "
            f"Matched-n replication on our 480-image seed=42 evaluation set yielded r=.{int(round(r50*100))} "
            f"(Supplementary Table S1), confirming that the gap with our primary n=5 estimate (r=.{int(round(s5['pearson_r']*100))}) "
            f"reflects sampling variance under low n."
        )
    elif 0.46 <= r50 <= 0.49:
        bucket = "B_pipeline_differs"
        sentence = (
            f" For InternVL-3.5-8B arousal, [8] reports r=.{int(round(NOWICKI_R*100))} using n=50 at T=.5, "
            f"versus our r=.{int(round(s5['pearson_r']*100))} using n=5. "
            f"Matched-n replication (n=50, T=.5) on the same 480 images yielded r=.{int(round(r50*100))}, "
            f"indicating the divergence with [8] reflects pipeline choices (prompt, decoding, or preprocessing) "
            f"rather than sampling variance."
        )
    elif 0.49 < r50 < 0.55:
        bucket = "C_partial_close"
        sentence = (
            f" For InternVL-3.5-8B arousal, [8] reports r=.{int(round(NOWICKI_R*100))} using n=50 at T=.5, "
            f"versus our r=.{int(round(s5['pearson_r']*100))} using n=5. "
            f"Matched-n replication yielded r=.{int(round(r50*100))}, closing part of the gap; "
            f"the residual difference (Δ={NOWICKI_R - r50:+.2f}) plausibly reflects pipeline choices."
        )
    else:  # unexpected extremes
        bucket = "D_unexpected"
        sentence = (
            f" [MANUAL REVIEW] Matched-n replication (n=50, T=.5) on the same 480 images returned r={r50:.3f}, "
            f"which falls outside expected buckets. Compare against Nowicki's r={NOWICKI_R:.2f} and "
            f"original n=5 r={s5['pearson_r']:.3f} before drafting C5."
        )

    summary = {
        "nowicki_reported_r": NOWICKI_R,
        "ours_n5": s5,
        "ours_n50": s50,
        "delta_n50_minus_n5": delta_vs_ours,
        "delta_n50_minus_nowicki": delta_vs_now,
        "bucket": bucket,
        "recommended_c5_sentence": sentence.strip(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("\n=== Recommended C5 sentence ===")
    print(sentence.strip())


if __name__ == "__main__":
    main()
