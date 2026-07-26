"""S7 stratified bootstrap + TOST equivalence for 480 vs 367.

Requirements:
  * within-category (target/dominant_emotion) stratified resample
  * image-level (keep all 6 dims for a resampled image together)
  * 10k draws
  * Δ = r_367 − r_480 with 95% bootstrap CI
  * BH-FDR across the six dimensions (one family, not 12)
  * TOST equivalence with pre-registered margin |Δr| ≤ 0.10
      → equivalence declared iff 90% CI ⊂ (-margin, +margin)
        (this is TOST at α=0.05 per side)
  * "no significant difference" != "equivalent" — we report both

Inputs:
  --pred480  results/phase1/laigai_zs/predictions.csv
  --pred367  results/heldout/<model>_heldout367/predictions.csv
  --output_dir  results/heldout/<model>_statistics/

Outputs:
  metrics_with_ci.csv       subset × dim: r_hat + 95% CI
  subset_differences.csv    dim: Δr + 95% CI + BH-FDR q
  equivalence_tests.csv     dim: 90% CI + equivalence yes/no
  bootstrap_draws.npz       raw draws for downstream plotting
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr


REPO = Path(__file__).resolve().parents[2]
DISCRETE = ["amusement", "awe", "anger", "attachment_love", "craving", "disgust",
            "excitement", "fear", "joy", "neutral", "nurturant_love", "sadness"]


def load_meta():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from preflight_manifest import load_full_laigai
    df = load_full_laigai()
    disc_cols = [f"{e}_mean" for e in DISCRETE]
    df["dominant_emotion"] = df[disc_cols].idxmax(axis=1).str.replace("_mean", "", regex=False)
    return df[["image_path", "dominant_emotion"]].drop_duplicates("image_path")


def wide_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot to image × dim table, keep dominant_emotion once per image."""
    piv = df.pivot_table(index=["image_path", "dominant_emotion"],
                         columns="dim_name",
                         values=["gt", "pred_mean"])
    # Flatten MultiIndex columns first, THEN reset index so single-name cols stay clean
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    piv = piv.reset_index()
    return piv


def pearson_safe(a, b):
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return pearsonr(a, b)[0]


def within_cat_macro_r(gt: np.ndarray, pr: np.ndarray, cats: np.ndarray, min_n=5) -> float:
    rs = []
    for c in np.unique(cats):
        m = cats == c
        if m.sum() < min_n:
            continue
        r = pearson_safe(gt[m], pr[m])
        if np.isfinite(r):
            rs.append(r)
    return float(np.mean(rs)) if rs else np.nan


def _boot_chunk(args):
    """Worker: run `n_chunk` draws with rng seeded from `seed`. Standalone
    so it's pickle-friendly for multiprocessing."""
    df_wide_np, cats_all, idx_by_cat, dims, dim_col_idx, n_chunk, seed = args
    rng = np.random.default_rng(seed)
    unique_cats = list(idx_by_cat.keys())
    overall = {d: np.full(n_chunk, np.nan) for d in dims}
    within = {d: np.full(n_chunk, np.nan) for d in dims}

    for b in range(n_chunk):
        picks = np.concatenate([
            rng.choice(idx_by_cat[c], size=len(idx_by_cat[c]), replace=True)
            for c in unique_cats
        ])
        cats_b = cats_all[picks]
        sub_rows = df_wide_np[picks]
        for d in dims:
            gt_col_i, pr_col_i = dim_col_idx[d]
            if gt_col_i is None:
                continue
            gt = sub_rows[:, gt_col_i]
            pr = sub_rows[:, pr_col_i]
            mask = ~(np.isnan(gt) | np.isnan(pr))
            if mask.sum() < 20:
                continue
            overall[d][b] = pearson_safe(gt[mask], pr[mask])
            within[d][b] = within_cat_macro_r(gt[mask], pr[mask], cats_b[mask])
    return overall, within


def bootstrap_subset(df_wide: pd.DataFrame, dims: list[str], n_boot: int, seed: int,
                     n_workers: int | None = None):
    """Stratified image-level bootstrap. Parallel via multiprocessing.

    track fraction of invalid replicates (NaN r) too.
    """
    import os
    from concurrent.futures import ProcessPoolExecutor

    if n_workers is None:
        n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK",
                                       str(max(1, (os.cpu_count() or 2) - 1))))

    cats_all = df_wide["dominant_emotion"].values
    unique_cats = np.unique(cats_all)
    idx_by_cat = {c: np.where(cats_all == c)[0] for c in unique_cats}

    # Build a compact numeric view for workers (avoid shipping full pandas DataFrame)
    gt_col_map, pr_col_map = {}, {}
    numeric_cols = []
    for d in dims:
        gt_c = f"gt_{d}"; pr_c = f"pred_mean_{d}"
        if gt_c in df_wide.columns:
            numeric_cols.extend([gt_c, pr_c])
            gt_col_map[d] = gt_c
            pr_col_map[d] = pr_c
    df_num = df_wide[numeric_cols].to_numpy(dtype=float)
    dim_col_idx = {}
    for d in dims:
        if d in gt_col_map:
            dim_col_idx[d] = (numeric_cols.index(gt_col_map[d]),
                              numeric_cols.index(pr_col_map[d]))
        else:
            dim_col_idx[d] = (None, None)

    # Split draws across workers
    chunks = [n_boot // n_workers] * n_workers
    for i in range(n_boot - sum(chunks)):
        chunks[i] += 1
    seeds = [seed + 1000 * i for i in range(n_workers)]  # independent RNG streams
    tasks = [(df_num, cats_all, idx_by_cat, dims, dim_col_idx, chunks[i], seeds[i])
             for i in range(n_workers)]

    print(f"[bootstrap] {n_workers} workers, chunks={chunks}", flush=True)
    overall_all = {d: [] for d in dims}
    within_all = {d: [] for d in dims}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for chunk_overall, chunk_within in ex.map(_boot_chunk, tasks):
            for d in dims:
                overall_all[d].append(chunk_overall[d])
                within_all[d].append(chunk_within[d])
    overall = {d: np.concatenate(overall_all[d]) for d in dims}
    within = {d: np.concatenate(within_all[d]) for d in dims}
    return overall, within


def invalid_fraction(arr: np.ndarray) -> float:
    return float(np.isnan(arr).mean())


def ci(arr: np.ndarray, level=0.95):
    a = arr[~np.isnan(arr)]
    if a.size == 0:
        return np.nan, np.nan
    lo, hi = np.quantile(a, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def bh_fdr(pvals: np.ndarray, alpha=0.05):
    """Benjamini-Hochberg FDR. Returns q-values and reject-mask."""
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * m / (np.arange(m) + 1)
    # Enforce monotonicity
    q = np.minimum.accumulate(q[::-1])[::-1]
    q_full = np.empty_like(q); q_full[order] = np.clip(q, 0, 1)
    return q_full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred480", default=str(REPO / "results/phase1/laigai_zs/predictions.csv"))
    ap.add_argument("--pred367", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eq_margin", type=float, default=0.10,
                    help="Pre-registered equivalence margin for TOST on Δr.")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = load_meta()
    df480 = pd.read_csv(args.pred480).merge(meta, on="image_path", how="inner")
    df367 = pd.read_csv(args.pred367).merge(meta, on="image_path", how="inner")
    print(f"[data] 480 n_rows={len(df480)}, 367 n_rows={len(df367)}")

    dims = sorted(set(df480["dim_name"]) & set(df367["dim_name"]))
    print(f"[dims] {dims}")

    wide480 = wide_predictions(df480)
    wide367 = wide_predictions(df367)
    print(f"[wide] 480 n_img={len(wide480)}, 367 n_img={len(wide367)}")

    print(f"[bootstrap] {args.n_boot} draws, stratified by dominant_emotion")
    o480, w480 = bootstrap_subset(wide480, dims, args.n_boot, args.seed)
    o367, w367 = bootstrap_subset(wide367, dims, args.n_boot, args.seed + 1)
    print("[bootstrap] done")

    # Point estimates on original data (no bootstrap)
    def point(df_wide, dim):
        gt = df_wide[f"gt_{dim}"].values
        pr = df_wide[f"pred_mean_{dim}"].values
        m = ~(np.isnan(gt) | np.isnan(pr))
        c = df_wide["dominant_emotion"].values[m]
        return pearson_safe(gt[m], pr[m]), within_cat_macro_r(gt[m], pr[m], c)

    # 1. metrics_with_ci
    mrows = []
    for d in dims:
        p_o480, p_w480 = point(wide480, d)
        p_o367, p_w367 = point(wide367, d)
        for subset, o, w, p_o, p_w in [
            ("original_480", o480, w480, p_o480, p_w480),
            ("heldout_367",  o367, w367, p_o367, p_w367),
        ]:
            lo_o, hi_o = ci(o[d])
            lo_w, hi_w = ci(w[d])
            mrows.append(dict(
                subset=subset, dim=d,
                overall_r=p_o, overall_ci_lo=lo_o, overall_ci_hi=hi_o,
                within_cat_r=p_w, within_ci_lo=lo_w, within_ci_hi=hi_w,
            ))
    m_df = pd.DataFrame(mrows)
    m_df.to_csv(out_dir / "metrics_with_ci.csv", index=False)

    # 2. subset_differences: Δ = 367 - 480 (per draw independently sampled)
    dif_rows = []
    for d in dims:
        d_o = o367[d] - o480[d]
        d_w = w367[d] - w480[d]
        for metric, arr in [("overall_r", d_o), ("within_cat_r", d_w)]:
            lo, hi = ci(arr)
            # p-value for Δ != 0 (two-sided, bootstrap null via symmetry)
            a = arr[~np.isnan(arr)]
            if a.size:
                p = 2 * min((a > 0).mean(), (a < 0).mean())
                p = max(p, 1e-4)  # bootstrap resolution floor
            else:
                p = np.nan
            dif_rows.append(dict(
                dim=d, metric=metric,
                delta_mean=float(np.nanmean(arr)),
                delta_ci_lo=lo, delta_ci_hi=hi,
                p_two_sided=p,
            ))
    dif_df = pd.DataFrame(dif_rows)
    # BH-FDR within each metric family (6 dims each)
    for metric in dif_df["metric"].unique():
        mask = dif_df["metric"] == metric
        dif_df.loc[mask, "q_bh_fdr"] = bh_fdr(dif_df.loc[mask, "p_two_sided"].values)
    dif_df.to_csv(out_dir / "subset_differences.csv", index=False)

    # 3. equivalence_tests: 90% bootstrap CI on Δ must lie inside (-margin, +margin)
    # report primary at 0.10, plus 0.05 (stringent) and 0.15 (permissive)
    # as sensitivity, without changing the pre-registered primary.
    margins = sorted({0.05, args.eq_margin, 0.15})
    eq_rows = []
    for d in dims:
        for metric, arr in [("overall_r", o367[d] - o480[d]),
                            ("within_cat_r", w367[d] - w480[d])]:
            lo90, hi90 = ci(arr, level=0.90)
            row = dict(dim=d, metric=metric,
                       delta_ci90_lo=lo90, delta_ci90_hi=hi90)
            for m in margins:
                equiv = (lo90 > -m) and (hi90 < m)
                tag = "eq_at_margin_" + f"{m:.2f}".replace('.', '')
                row[tag] = bool(equiv)
            row["primary_margin"] = args.eq_margin
            eq_rows.append(row)
    eq_df = pd.DataFrame(eq_rows)
    eq_df.to_csv(out_dir / "equivalence_tests.csv", index=False)

    # 4. Save raw draws + invalid-replicate diagnostics
    np.savez_compressed(
        out_dir / "bootstrap_draws.npz",
        dims=np.array(dims),
        overall_480={d: o480[d] for d in dims},
        within_480={d: w480[d] for d in dims},
        overall_367={d: o367[d] for d in dims},
        within_367={d: w367[d] for d in dims},
    )

    # report fraction of invalid replicates
    inv_rows = []
    for d in dims:
        inv_rows.append(dict(
            dim=d,
            overall_480_invalid=invalid_fraction(o480[d]),
            within_480_invalid=invalid_fraction(w480[d]),
            overall_367_invalid=invalid_fraction(o367[d]),
            within_367_invalid=invalid_fraction(w367[d]),
        ))
    pd.DataFrame(inv_rows).to_csv(out_dir / "invalid_replicate_fraction.csv", index=False)

    # Print summary
    print("\n=== POINT ESTIMATES ===")
    print(m_df.to_string(index=False, float_format="%.3f"))
    print("\n=== SUBSET DIFFERENCES (Δ = 367 − 480) with BH-FDR q ===")
    print(dif_df.to_string(index=False, float_format="%.3f"))
    print(f"\n=== EQUIVALENCE TESTS (margin |Δr| ≤ {args.eq_margin}) ===")
    print(eq_df.to_string(index=False, float_format="%.3f"))
    print(f"\n[DONE] outputs in {out_dir}")


if __name__ == "__main__":
    main()
