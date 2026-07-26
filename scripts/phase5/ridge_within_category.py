"""Phase 5: Ridge-regression mechanistic probe on InternVL3.5 vision embeddings.

For each LAI-GAI dimension d:
  (a) Baseline: within-category Pearson r of the raw VLM rating (already
      computed in Phase 1; we re-derive here for self-containedness).
  (b) Probe: 5-fold CV ridge regression on the vision encoder embeddings
      X (N, D) -> human gt y (N,). Restrict to one dominant emotion at a time
      and compute per-category Pearson r between predicted and gt.

If the probe within-category r is materially higher than the VLM rating's
within-category r, the visual encoder carries within-category intensity signal
that the VLM's rating decoder is failing to use. If they are similar (or both
~0), the deficit is already at the encoder level.

Outputs:
    results/phase5/ridge_within_category.csv         (dim x category)
    results/phase5/ridge_summary.csv                 (dim, mean across cats)

CPU-only, fast (~30s).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold


LAIGAI_DIMS = ["positive", "negative", "calm", "aroused", "approach", "avoid"]
DIM_GT_COL = {
    "positive": "positive_mean", "negative": "negative_mean",
    "calm": "calm_mean", "aroused": "aroused_mean",
    "approach": "approach_mean", "avoid": "avoid_mean",
}
DOM_EMOTIONS_FOR_DOM = [
    "amusement", "awe", "anger", "attachment_love", "craving", "disgust",
    "excitement", "fear", "joy", "neutral", "nurturant_love", "sadness",
]


def load_full_laigai() -> pd.DataFrame:
    splits_dir = Path("/scr/user/lyz9273/LAI-GAI-vlm/data/splits/laigai")
    parts = []
    for s in ("train", "val", "test"):
        p = splits_dir / f"{s}.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
    df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["image_path"]).reset_index(drop=True)
    df = df[df["dataset_name"] == "laigai"].reset_index(drop=True)
    phase1_csv = "/scr/user/lyz9273/LAI-GAI-vlm/results/phase1/laigai_zs/predictions.csv"
    if Path(phase1_csv).exists():
        keep = set(pd.read_csv(phase1_csv)["image_path"].unique())
        df = df[df["image_path"].isin(keep)].reset_index(drop=True)
    return df


def derive_dominant(df: pd.DataFrame) -> pd.Series:
    cols = [f"{e}_mean" for e in DOM_EMOTIONS_FOR_DOM]
    arr = df[cols].values
    idx = np.argmax(arr, axis=1)
    return pd.Series([DOM_EMOTIONS_FOR_DOM[i] for i in idx], index=df.index)


def ridge_within_cat_cv(X: np.ndarray, y: np.ndarray, cat: np.ndarray, n_folds: int = 5, seed: int = 42):
    """5-fold CV (stratified-ish by dominant emotion). Per-category Pearson r between
    held-out ridge predictions and gt. Returns per-cat dict {cat: r}."""
    pred = np.full(len(y), np.nan)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for tr, te in kf.split(X):
        ridge = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(X[tr], y[tr])
        pred[te] = ridge.predict(X[te])

    out = {}
    for c in DOM_EMOTIONS_FOR_DOM:
        mask = (cat == c)
        if mask.sum() < 5:
            continue
        if np.std(pred[mask]) < 1e-10 or np.std(y[mask]) < 1e-10:
            continue
        r, _ = pearsonr(pred[mask], y[mask])
        out[c] = (r, mask.sum())
    return out, pred


def vlm_within_cat_baseline(pred: np.ndarray, y: np.ndarray, cat: np.ndarray):
    out = {}
    for c in DOM_EMOTIONS_FOR_DOM:
        mask = (cat == c)
        if mask.sum() < 5:
            continue
        if np.std(pred[mask]) < 1e-10 or np.std(y[mask]) < 1e-10:
            continue
        r, _ = pearsonr(pred[mask], y[mask])
        out[c] = (r, mask.sum())
    return out


def load_vlm_predictions():
    p = Path("/scr/user/lyz9273/LAI-GAI-vlm/results/phase1/laigai_zs/predictions.csv")
    df = pd.read_csv(p)
    pivot = df.pivot_table(index="image_path", columns="dim_name", values="pred_mean", aggfunc="first").reset_index()
    return pivot


VLM_DIM_NAME_MAP = {
    "positive": "positive", "negative": "negative",
    "calm": "calm", "aroused": "aroused",
    "approach": "motivated to approach", "avoid": "motivated to avoid",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_path", default="/scr/user/lyz9273/LAI-GAI-vlm/results/phase5/internvl_embeddings_laigai.npy")
    ap.add_argument("--meta_path", default="/scr/user/lyz9273/LAI-GAI-vlm/results/phase5/internvl_embeddings_meta.csv")
    ap.add_argument("--out_dir", default="/scr/user/lyz9273/LAI-GAI-vlm/results/phase5")
    ap.add_argument("--n_folds", type=int, default=5)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading embeddings + LAI-GAI gt + InternVL3.5 raw predictions", flush=True)
    X = np.load(args.emb_path)
    meta = pd.read_csv(args.meta_path)
    df_full = load_full_laigai()
    # Align: meta order is the order embeddings were extracted (matches df_full)
    df_full = df_full.set_index("sample_id").loc[meta["sample_id"].values].reset_index()
    assert len(df_full) == len(X), f"meta {len(X)} vs gt {len(df_full)}"

    cat = derive_dominant(df_full).values
    print(f"Embeddings: {X.shape}, cats: {pd.Series(cat).value_counts().to_dict()}", flush=True)

    vlm_pivot = load_vlm_predictions()
    df_full = df_full.merge(vlm_pivot, on="image_path", how="left", suffixes=("", "_vlm"))

    rows = []
    summary = []
    for dim in LAIGAI_DIMS:
        gt_col = DIM_GT_COL[dim]
        y = df_full[gt_col].values.astype(np.float32)
        vlm_col = VLM_DIM_NAME_MAP[dim]
        vlm_pred = df_full[vlm_col].values.astype(np.float32)

        # Drop any rows with missing data
        ok = ~np.isnan(y) & ~np.isnan(vlm_pred)
        Xd = X[ok]; yd = y[ok]; vd = vlm_pred[ok]; cd = cat[ok]

        # (a) Ridge probe within-cat r
        ridge_per_cat, ridge_pred = ridge_within_cat_cv(Xd, yd, cd, n_folds=args.n_folds)
        # (b) VLM raw rating within-cat r
        vlm_per_cat = vlm_within_cat_baseline(vd, yd, cd)

        ridge_rs = [v[0] for v in ridge_per_cat.values()]
        vlm_rs = [v[0] for v in vlm_per_cat.values()]
        ridge_mean = float(np.mean(ridge_rs)) if ridge_rs else float("nan")
        vlm_mean = float(np.mean(vlm_rs)) if vlm_rs else float("nan")

        summary.append({
            "dim": dim, "n": int(ok.sum()),
            "vlm_within_cat_r_mean": vlm_mean, "vlm_n_cats": len(vlm_per_cat),
            "ridge_within_cat_r_mean": ridge_mean, "ridge_n_cats": len(ridge_per_cat),
            "delta_ridge_minus_vlm": ridge_mean - vlm_mean,
        })

        for c in sorted(set(list(ridge_per_cat.keys()) + list(vlm_per_cat.keys()))):
            r_ridge = ridge_per_cat.get(c, (np.nan, 0))[0]
            r_vlm = vlm_per_cat.get(c, (np.nan, 0))[0]
            n = ridge_per_cat.get(c, vlm_per_cat.get(c, (np.nan, 0)))[1]
            rows.append({"dim": dim, "category": c, "n": n, "vlm_r": r_vlm, "ridge_r": r_ridge,
                         "delta": r_ridge - r_vlm})

    pd.DataFrame(rows).to_csv(out_dir / "ridge_within_category.csv", index=False)
    pd.DataFrame(summary).to_csv(out_dir / "ridge_summary.csv", index=False)

    print("\n===== SUMMARY (mean within-category r across categories) =====", flush=True)
    print(f"{'Dim':<10} {'VLM rating':>12} {'Ridge probe':>12} {'Δ':>8}", flush=True)
    for s in summary:
        print(f"{s['dim']:<10} {s['vlm_within_cat_r_mean']:>12.3f} {s['ridge_within_cat_r_mean']:>12.3f} "
              f"{s['delta_ridge_minus_vlm']:>+8.3f}", flush=True)
    print(f"\nFiles: {out_dir}/ridge_within_category.csv, ridge_summary.csv", flush=True)


if __name__ == "__main__":
    main()
