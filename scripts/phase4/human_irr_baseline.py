"""Quick-win #3: Human inter-rater disagreement as a floor for within-quadrant r.

IAPS and NAPS distribute each image's per-subject rating mean AND std.
std_human ≈ within-image disagreement among ~100 human raters.
Compute: (a) average human std per quadrant, (b) VLM within-quadrant r vs
the implied upper bound given the human noise floor.

This answers the reviewer question "is within-cat r = 0.2 alarming, or is
it consistent with the intrinsic noise in the human gold standard itself?".
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import pearsonr

ROOT = Path("/scr/user/lyz9273/LAI-GAI-vlm")


def assign_quadrant(v, a, v_med, a_med):
    return ("HV" if v >= v_med else "LV") + "_" + ("HA" if a >= a_med else "LA")


RAW_MAP = {
    "iaps": Path("/scr/user/lyz9273/LAI-GAI/data/raw/iaps_real.csv"),
    "naps": Path("/scr/user/lyz9273/LAI-GAI/data/raw/naps_real.csv"),
}


def analyze(dataset, scale):
    # Use the raw dataset file which preserves valence_sd / arousal_sd
    # (per-image SD across human raters, NOT the z-scored valence_std).
    raw_path = RAW_MAP[dataset]
    df = pd.read_csv(raw_path)
    # raw has Windows paths; match by basename to Phase 1 predictions
    import os
    df["_bn"] = df["image_path"].apply(lambda p: p.replace(chr(92), "/").rsplit("/", 1)[-1])
    p1 = pd.read_csv(ROOT / f"results/phase1/{dataset}_zs/predictions.csv")
    p1["_bn"] = p1["image_path"].apply(os.path.basename)
    keep = set(p1["_bn"].unique())
    df = df[df["_bn"].isin(keep)].copy()

    if "valence_sd" not in df.columns or "arousal_sd" not in df.columns:
        print(f"[{dataset}] no valence_sd/arousal_sd cols; skip")
        return None

    v_med = df["valence_raw"].median(); a_med = df["arousal_raw"].median()
    df["quadrant"] = df.apply(lambda r: assign_quadrant(r["valence_raw"], r["arousal_raw"], v_med, a_med), axis=1)

    # Aggregate human noise per quadrant
    print(f"\n=== {dataset.upper()} human inter-rater disagreement (scale 1-{scale}) ===")
    print("  Per-quadrant mean of per-image human SD (valence_sd / arousal_sd):")
    for q, g in df.groupby("quadrant"):
        print(f"    {q}: n={len(g):4d}  val_sd={g['valence_sd'].mean():.3f}  aro_sd={g['arousal_sd'].mean():.3f}")

    # Compute within-quadrant GT std — the ceiling any monotone ranker can aim for
    rows = []
    for dim, col, sd_col in [("valence", "valence_raw", "valence_sd"),
                              ("arousal", "arousal_raw", "arousal_sd")]:
        within_gt_stds = []
        for q, g in df.groupby("quadrant"):
            if len(g) >= 5:
                within_gt_stds.append(g[col].std())
        mean_within_gt = float(np.mean(within_gt_stds))
        mean_human = df[sd_col].mean()
        snr = mean_within_gt / mean_human if mean_human > 0 else float("nan")
        rows.append({
            "dataset": dataset, "dim": dim,
            "mean_within_quadrant_gt_std": round(mean_within_gt, 3),
            "mean_human_per_image_sd": round(mean_human, 3),
            "signal_to_noise": round(snr, 3),
        })

    # Compute a noise-aware *upper bound* on Pearson r within quadrant:
    # Classical attenuation: r_obs ≤ sqrt(rho_xx) where rho_xx = reliability.
    # Reliability per image ≈ 1 - var(noise) / var(signal + noise);
    # across a quadrant, reliability ≈ var_within_gt / (var_within_gt + var_human)
    for r in rows:
        sg = r["mean_within_quadrant_gt_std"] ** 2
        sn = r["mean_human_per_image_sd"] ** 2
        rho_xx = sg / (sg + sn) if (sg + sn) > 0 else float("nan")
        r["noise_ceiling_within_quadrant_r"] = round(float(np.sqrt(rho_xx)), 3)

    out = pd.DataFrame(rows)
    print()
    print(out.to_string(index=False))
    return out


all_out = []
for ds, sc in [("iaps", 9), ("naps", 7)]:
    r = analyze(ds, sc)
    if r is not None:
        all_out.append(r)

if all_out:
    final = pd.concat(all_out, ignore_index=True)
    final.to_csv(ROOT / "results/phase4/human_irr_noise_ceiling.csv", index=False)
    print(f"\nSaved to results/phase4/human_irr_noise_ceiling.csv")

    # Compare to our observed within-quadrant r from Qwen2-VL
    print("\n=== Interpretation ===")
    qwen_within = {
        ("iaps","valence"): 0.023, ("iaps","arousal"): 0.402,
        ("naps","valence"): 0.201, ("naps","arousal"): 0.300,
    }
    for _, r in final.iterrows():
        k = (r["dataset"], r["dim"])
        obs = qwen_within.get(k)
        if obs is None: continue
        ceil = r["noise_ceiling_within_quadrant_r"]
        gap = ceil - obs
        verdict = "VLM far below ceiling (genuine failure)" if gap > 0.1 \
            else ("VLM near/above ceiling (noise floor explains most shortfall)" if gap < 0.05 \
            else "VLM approaches ceiling")
        print(f"  {r['dataset'].upper()} {r['dim']}: obs={obs:.3f} ceiling={ceil:.3f} gap={gap:+.3f}  → {verdict}")
    print("\nInterpretation (nuanced):")
    print("  - For VALENCE, VLM within-quadrant r (0.02-0.20) is far below the noise ceiling (0.42-0.45):")
    print("    humans have 2-20x more within-quadrant signal than the VLM extracts. Real collapse.")
    print("  - For AROUSAL, VLM within-quadrant r is at or above the noise ceiling: the shortfall is")
    print("    partly a noise-floor ceiling effect, not purely model failure. VLM saturates what the")
    print("    per-image human SD permits. Improving would require more raters per image, not better VLM.")
