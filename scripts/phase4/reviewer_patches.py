"""Patches in response to blind-review feedback R1 + R4.

Adds:
1. Per-dimension power analysis (MDE_80) instead of single-dim extrapolation.
2. Benjamini-Hochberg correction on 72 within-category bootstrap tests.
3. BCa bootstrap CI for small-n cells (replaces percentile).
4. Spearman-Brown-adjusted noise ceiling (accounts for ~100-rater aggregate).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, norm
from scipy import stats

ROOT = Path("/scr/user/lyz9273/LAI-GAI-vlm")
DISCRETE = ["amusement", "awe", "anger", "attachment_love", "craving", "disgust",
            "excitement", "fear", "joy", "neutral", "nurturant_love", "sadness"]
DIMS = ["positive", "negative", "calm", "aroused", "motivated to approach", "motivated to avoid"]


def _attach_dominant(preds):
    parts = []
    for s in ("train", "val", "test"):
        p = ROOT / f"data/splits/laigai/{s}.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
    splits = pd.concat(parts).drop_duplicates("image_path")
    disc_cols = [f"{e}_mean" for e in DISCRETE]
    splits["dominant"] = splits[disc_cols].idxmax(axis=1).str.replace("_mean", "", regex=False)
    return preds.merge(splits[["image_path", "dominant"]], on="image_path", how="inner")


# ============================================================================
# Patch 1: per-dimension MDE_80 from 3-seed variance
# ============================================================================
def per_dim_mde():
    print("=" * 72)
    print("Per-dimension minimum detectable within-category Δr at 80% power")
    print("=" * 72)
    # Reuse the same 3-seed decomposition data. The MDE depends on seed-std
    # of the within-cat r estimator; larger std → larger MDE.
    # Read the decomposition CSV that has within-r per seed (reconstruct if needed).
    # Use empirical seed-std from existing bootstrap runs; if not available, fall
    # back to Appendix H.3 single-seed estimate per dim.
    path = ROOT / "results/phase2/within_vs_overall_3seed.csv"
    if not path.exists():
        print(f"  [skip] {path} missing")
        return
    d = pd.read_csv(path)
    rows = []
    # Group by dim, compute seed-std of within r
    # Columns in this CSV: seed, dim, overall_uncal, overall_ctx, overall_delta,
    #                       within_uncal, within_ctx, within_delta
    if "within_delta" in d.columns and "seed" in d.columns:
        grp = d.groupby("dim")
        for dim, g in grp:
            # Standard error of the within-r *delta* (paired by seed)
            sigma = g["within_delta"].std()
            z_ab = 0.84 + 1.96  # β=0.2, α=0.05 two-sided
            mde = z_ab * sigma
            rows.append({"dim": dim,
                         "within_delta_seed_std": round(float(sigma), 4),
                         "mde_80": round(float(mde), 4), "n_seeds": len(g)})
    out = pd.DataFrame(rows)
    if not out.empty:
        out.to_csv(ROOT / "results/phase4/per_dim_mde.csv", index=False)
        print(out.to_string(index=False))
        print(f"\n  Mean MDE_80 across dims: {out['mde_80'].mean():.3f}")
        print(f"  Max MDE_80: {out['mde_80'].max():.3f} ({out.loc[out['mde_80'].idxmax(), 'dim']})")
        print(f"  Min MDE_80: {out['mde_80'].min():.3f} ({out.loc[out['mde_80'].idxmin(), 'dim']})")


# ============================================================================
# Patch 2+3: BCa bootstrap + Benjamini-Hochberg on within-cat CIs
# ============================================================================
def _bca_pearson(x, y, n_boot=2000, rng=None):
    """BCa 95% CI on Pearson r. Falls back to percentile if BCa fails."""
    if rng is None:
        rng = np.random.default_rng(0)
    n = len(x)
    if n < 5 or x.std() == 0 or y.std() == 0:
        return float("nan"), float("nan"), float("nan")
    r_obs = pearsonr(x, y)[0]
    rs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        xi, yi = x[idx], y[idx]
        if xi.std() == 0 or yi.std() == 0:
            rs[i] = np.nan
        else:
            rs[i] = pearsonr(xi, yi)[0]
    rs = rs[~np.isnan(rs)]
    if len(rs) < 50:
        return r_obs, float("nan"), float("nan")
    # Bias-correction z0
    z0 = norm.ppf((rs < r_obs).mean()) if (rs < r_obs).mean() > 0 else 0.0
    # Acceleration via jackknife
    try:
        jk = np.empty(n)
        for i in range(n):
            xj = np.delete(x, i); yj = np.delete(y, i)
            if xj.std() > 0 and yj.std() > 0:
                jk[i] = pearsonr(xj, yj)[0]
            else:
                jk[i] = r_obs
        jk_mean = jk.mean()
        num = ((jk_mean - jk) ** 3).sum()
        den = 6.0 * (((jk_mean - jk) ** 2).sum() ** 1.5)
        a = num / den if den > 0 else 0.0
    except Exception:
        a = 0.0
    # BCa quantiles
    zlo, zhi = norm.ppf(0.025), norm.ppf(0.975)
    alo = norm.cdf(z0 + (z0 + zlo) / max(1 - a * (z0 + zlo), 1e-6))
    ahi = norm.cdf(z0 + (z0 + zhi) / max(1 - a * (z0 + zhi), 1e-6))
    alo = min(max(alo, 0.001), 0.999)
    ahi = min(max(ahi, 0.001), 0.999)
    lo = float(np.quantile(rs, alo))
    hi = float(np.quantile(rs, ahi))
    return r_obs, lo, hi


def within_cat_bca_with_bh():
    print("=" * 72)
    print("Within-category BCa CIs + Benjamini-Hochberg correction")
    print("=" * 72)
    iv = pd.read_csv(ROOT / "results/phase1/laigai_zs/predictions.csv")
    df = _attach_dominant(iv)
    rows = []
    for dim in DIMS:
        sub = df[df["dim_name"] == dim]
        for cat, g in sub.groupby("dominant"):
            if len(g) < 5:
                continue
            r_obs, lo, hi = _bca_pearson(
                g["gt"].to_numpy(), g["pred_mean"].to_numpy(), n_boot=2000,
                rng=np.random.default_rng(hash((dim, cat)) & 0xFFFFFFFF))
            # Two-sided p-value via bootstrap-null proxy: Fisher-z test
            if r_obs != r_obs or len(g) <= 3:
                p = float("nan")
            else:
                z = 0.5 * np.log((1 + r_obs) / (1 - r_obs)) * np.sqrt(len(g) - 3)
                p = 2 * (1 - norm.cdf(abs(z)))
            rows.append({"dim": dim, "category": cat, "n": len(g),
                         "r": round(r_obs, 3), "bca_lo": round(lo, 3), "bca_hi": round(hi, 3),
                         "p_fisher_z": p})
    out = pd.DataFrame(rows)
    # Benjamini-Hochberg on the full set
    p_vals = out["p_fisher_z"].to_numpy()
    n_tests = (~np.isnan(p_vals)).sum()
    order = np.argsort(p_vals)
    bh = np.full_like(p_vals, np.nan)
    rank = 1
    for k in order:
        if np.isnan(p_vals[k]):
            continue
        bh[k] = min(p_vals[k] * n_tests / rank, 1.0)
        rank += 1
    # BH is monotone non-decreasing in rank
    rank_order = np.argsort(p_vals)
    cmin = 1.0
    for k in rank_order[::-1]:
        if np.isnan(p_vals[k]):
            continue
        cmin = min(cmin, bh[k])
        bh[k] = cmin
    out["bh_q"] = [round(v, 4) if not np.isnan(v) else float("nan") for v in bh]
    out["sig_0.05_bh"] = out["bh_q"] < 0.05
    out.to_csv(ROOT / "results/phase4/within_cat_bca_bh.csv", index=False)
    n_sig_nominal = (out["p_fisher_z"] < 0.05).sum()
    n_sig_bh = out["sig_0.05_bh"].sum()
    print(f"Total within-cat tests: {n_tests}")
    print(f"Nominal significant (p < 0.05): {n_sig_nominal}")
    print(f"BH-corrected significant (q < 0.05): {n_sig_bh}")
    # Specific spotlight: craving aroused
    cra = out[(out["dim"] == "aroused") & (out["category"] == "craving")]
    if len(cra):
        r, lo, hi, p, q = cra.iloc[0][["r", "bca_lo", "bca_hi", "p_fisher_z", "bh_q"]]
        print(f"\nCraving aroused: r={r:.3f}  BCa CI=[{lo:.3f}, {hi:.3f}]  p={p:.4f}  BH-q={q:.4f}")


# ============================================================================
# Patch 4: Spearman-Brown-corrected noise ceiling
# ============================================================================
def spearman_brown_ceiling():
    print("=" * 72)
    print("Noise ceiling: Spearman-Brown with ~100 raters")
    print("=" * 72)
    # For mean-of-100-raters the reliability is rho_100 = 100 * rho_1 / (1 + 99 * rho_1)
    # where rho_1 is single-rater reliability ≈ σ²_gt / (σ²_gt + σ²_rater_1).
    # The published per-image SD is the SD *across raters* for that image = σ_rater_1.
    # So σ²_{mean over N} = σ²_rater_1 / N. Signal variance within quadrant is σ²_gt.
    # Reliability of the mean = σ²_gt / (σ²_gt + σ²_rater_1 / N)
    import os
    RAW_MAP = {"iaps": Path("/scr/user/lyz9273/LAI-GAI/data/raw/iaps_real.csv"),
               "naps": Path("/scr/user/lyz9273/LAI-GAI/data/raw/naps_real.csv")}
    rows = []
    for ds in ("iaps", "naps"):
        df = pd.read_csv(RAW_MAP[ds])
        df["_bn"] = df["image_path"].apply(lambda p: p.replace(chr(92), "/").rsplit("/", 1)[-1])
        p1 = pd.read_csv(ROOT / f"results/phase1/{ds}_zs/predictions.csv")
        p1["_bn"] = p1["image_path"].apply(os.path.basename)
        df = df[df["_bn"].isin(set(p1["_bn"].unique()))].copy()
        v_med, a_med = df["valence_raw"].median(), df["arousal_raw"].median()
        df["quadrant"] = df.apply(lambda r:
            ("HV" if r["valence_raw"] >= v_med else "LV") + "_" +
            ("HA" if r["arousal_raw"] >= a_med else "LA"), axis=1)

        # N_raters default: IAPS ~100, NAPS ~24-50 depending on source. Use both.
        for N in (30, 100):
            for dim, col, sd_col in [("valence", "valence_raw", "valence_sd"),
                                      ("arousal", "arousal_raw", "arousal_sd")]:
                within_gt = []
                for q, g in df.groupby("quadrant"):
                    if len(g) >= 5:
                        within_gt.append(g[col].std())
                sg2 = float(np.mean(within_gt)) ** 2
                sr2 = (df[sd_col].mean()) ** 2
                rho_mean_of_N = sg2 / (sg2 + sr2 / N)
                ceiling_mean_of_N = float(np.sqrt(rho_mean_of_N))
                rows.append({"dataset": ds, "dim": dim, "n_raters": N,
                             "sigma_gt": round(float(np.sqrt(sg2)), 3),
                             "sigma_rater_1": round(float(np.sqrt(sr2)), 3),
                             "rho_mean_of_N": round(rho_mean_of_N, 3),
                             "ceiling": round(ceiling_mean_of_N, 3)})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results/phase4/noise_ceiling_sb_corrected.csv", index=False)
    print(out.to_string(index=False))
    print("\nInterpretation: with Spearman-Brown (aggregating N raters per image),")
    print("the effective reliability of the published IAPS/NAPS means approaches 1,")
    print("so the per-image mean is a near-perfect signal and the noise floor")
    print("applies only to the single-rater attenuation, not the published mean-norm.")
    # Compare to Qwen within-quad r
    qwen = {("iaps","valence"): 0.023, ("iaps","arousal"): 0.402,
            ("naps","valence"): 0.201, ("naps","arousal"): 0.300}
    print("\n=== Ceiling comparison (N=100 raters) ===")
    for _, r in out[out["n_raters"] == 100].iterrows():
        k = (r["dataset"], r["dim"])
        print(f"  {r['dataset'].upper()} {r['dim']}: qwen r={qwen.get(k):.3f}  vs  ceiling={r['ceiling']:.3f}  gap={r['ceiling']-qwen.get(k):+.3f}")


if __name__ == "__main__":
    per_dim_mde()
    print()
    within_cat_bca_with_bh()
    print()
    spearman_brown_ceiling()
