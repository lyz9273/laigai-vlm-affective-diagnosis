"""
Phase 2.1: Context integration — per-emotion-category error analysis.

Uses LAI-GAI's 12 discrete emotion labels (amusement, awe, anger, ...) to
assign each image a dominant context-emotion, then analyses how VLM
predictions on the 6 affective dimensions (positive/negative/calm/aroused/
approach/avoid) vary across categories. Also groups by filename prefix,
which encodes the intended emotion category from the dataset authors.

Questions answered:
  1. Which emotion categories does the VLM systematically mis-rate?
  2. Is the error pattern the same across dimensions, or category-specific?
  3. Does VLM zero-shot recover rank-order within a category
     (not just overall)?
  4. 3-class discretization: regression → low/med/high bucket, accuracy?

Inputs: Phase 1.1 predictions.csv + LAI-GAI splits with discrete labels.
No GPU required.

Usage:
    python scripts/phase2/context_emotion_analysis.py \
        --pred_dir results/phase1/laigai_zs \
        --splits_dir data/splits/laigai \
        --output_dir results/phase2/context_emotion
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

DISCRETE = [
    "amusement", "awe", "anger", "attachment_love", "craving", "disgust",
    "excitement", "fear", "joy", "neutral", "nurturant_love", "sadness",
]

DIM_CANONICAL = {
    "positive": "positive", "negative": "negative",
    "calm": "calm", "aroused": "aroused",
    "motivated to approach": "approach", "motivated to avoid": "avoid",
}


def parse_filename_prefix(path: str) -> str:
    """Extract the author-intended emotion from filename: e.g.
    'attachmentlove_new_12_ai_age2_...' -> 'attachment_love'
    'poshighnonsoc_19_...' -> 'poshighnonsoc'
    'anger_new_14_...' -> 'anger'
    """
    stem = Path(path).stem
    token = re.split(r"[_\d]", stem)[0]
    mapping = {"attachmentlove": "attachment_love", "nurturantlove": "nurturant_love"}
    return mapping.get(token, token)


def load_laigai_meta(splits_dir: Path) -> pd.DataFrame:
    parts = []
    for s in ("train", "val", "test"):
        p = splits_dir / f"{s}.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
    df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["image_path"])
    df = df[df["dataset_name"] == "laigai"].reset_index(drop=True)
    disc_cols = [f"{e}_mean" for e in DISCRETE]
    for c in disc_cols:
        if c not in df.columns:
            df[c] = np.nan
    dominant = df[disc_cols].idxmax(axis=1).str.replace("_mean", "", regex=False)
    df["dominant_emotion"] = dominant
    df["dominant_intensity"] = df[disc_cols].max(axis=1)
    df["filename_prefix"] = df["image_path"].apply(parse_filename_prefix)
    return df[["image_path", "dominant_emotion", "dominant_intensity", "filename_prefix"] + disc_cols]


def per_category_metrics(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows = []
    for (dim, cat), g in df.groupby(["dim_name", group_col]):
        if len(g) < 5:
            continue
        gt = g["gt"].values
        pr = g["pred_mean"].values
        bias = float(np.mean(pr - gt))
        mae = float(np.mean(np.abs(pr - gt)))
        if gt.std() > 0 and pr.std() > 0 and len(g) > 2:
            r = float(pearsonr(gt, pr)[0])
        else:
            r = float("nan")
        rows.append({
            "dim": DIM_CANONICAL.get(dim, dim),
            group_col: cat,
            "n": len(g),
            "gt_mean": round(float(gt.mean()), 4),
            "pred_mean": round(float(pr.mean()), 4),
            "bias": round(bias, 4),
            "mae": round(mae, 4),
            "r": round(r, 4) if not np.isnan(r) else None,
        })
    return pd.DataFrame(rows)


def discretization_accuracy(df: pd.DataFrame) -> pd.DataFrame:
    """3-class low/med/high on per-dimension quantile bins."""
    rows = []
    for dim, g in df.groupby("dim_name"):
        if len(g) < 30:
            continue
        gt = g["gt"].values
        pr = g["pred_mean"].values
        # Quantile bins from GT distribution
        q33, q67 = np.quantile(gt, [0.33, 0.67])

        def bucket(x):
            return np.where(x <= q33, 0, np.where(x <= q67, 1, 2))

        gt_c = bucket(gt)
        pr_c = bucket(pr)
        acc = float((gt_c == pr_c).mean())
        # Adjacency (off-by-at-most-one)
        adj = float((np.abs(gt_c - pr_c) <= 1).mean())
        # Per-class recall
        per_class = {}
        for k, name in enumerate(["low", "med", "high"]):
            m = gt_c == k
            if m.sum() > 0:
                per_class[name] = round(float((pr_c[m] == k).mean()), 4)
            else:
                per_class[name] = None
        rows.append({
            "dim": DIM_CANONICAL.get(dim, dim), "n": len(g),
            "gt_q33": round(float(q33), 4), "gt_q67": round(float(q67), 4),
            "acc_3class": round(acc, 4), "adjacent_acc": round(adj, 4),
            **{f"recall_{k}": v for k, v in per_class.items()},
        })
    return pd.DataFrame(rows)


def main(args):
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    pred = pd.read_csv(Path(args.pred_dir) / "predictions.csv")
    meta = load_laigai_meta(Path(args.splits_dir))
    print(f"Loaded {len(pred)} preds, {len(meta)} meta rows")

    df = pred.merge(meta, on="image_path", how="inner")
    print(f"Joined: {len(df)} preds (across {df['dominant_emotion'].nunique()} dominant emotions)")

    # ── A. Per-dominant-emotion breakdown ──
    print("\n" + "=" * 70)
    print("PER DOMINANT EMOTION (12-class soft label → argmax)")
    print("=" * 70)
    by_dom = per_category_metrics(df, "dominant_emotion")
    by_dom.to_csv(out / "metrics_by_dominant_emotion.csv", index=False)

    # Print worst-bias category per dim
    for dim, g in by_dom.groupby("dim"):
        if len(g) < 2:
            continue
        worst = g.loc[g["bias"].abs().idxmax()]
        best = g.loc[g["bias"].abs().idxmin()]
        print(f"  {dim:10s}: worst={worst['dominant_emotion']:16s} bias={worst['bias']:+.3f} "
              f"(n={worst['n']}) | best={best['dominant_emotion']:16s} bias={best['bias']:+.3f}")

    # ── B. Per-filename-prefix (author-intended category) ──
    print("\n" + "=" * 70)
    print("PER FILENAME-PREFIX (author-intended emotion)")
    print("=" * 70)
    by_pref = per_category_metrics(df, "filename_prefix")
    by_pref.to_csv(out / "metrics_by_filename_prefix.csv", index=False)
    print(f"  {df['filename_prefix'].nunique()} prefixes found")
    print(f"  top prefixes by count:")
    for p, n in df["filename_prefix"].value_counts().head(10).items():
        print(f"    {p:20s}: {n}")

    # ── C. Discretization accuracy ──
    print("\n" + "=" * 70)
    print("3-CLASS DISCRETIZATION (low/med/high from GT quantiles)")
    print("=" * 70)
    disc = discretization_accuracy(df)
    disc.to_csv(out / "discretization_accuracy.csv", index=False)
    for _, r in disc.iterrows():
        print(f"  {r['dim']:10s}: acc={r['acc_3class']:.4f} adj={r['adjacent_acc']:.4f} "
              f"| recall low/med/high = {r['recall_low']}/{r['recall_med']}/{r['recall_high']}")

    # ── D. Within-category correlation (r preservation when slicing) ──
    print("\n" + "=" * 70)
    print("WITHIN-CATEGORY PEARSON r (does VLM rank images WITHIN a category?)")
    print("=" * 70)
    rows = []
    for (dim, cat), g in df.groupby(["dim_name", "dominant_emotion"]):
        if len(g) < 10:
            continue
        gt = g["gt"].values
        pr = g["pred_mean"].values
        if gt.std() == 0 or pr.std() == 0:
            continue
        r = float(pearsonr(gt, pr)[0])
        rows.append({"dim": DIM_CANONICAL.get(dim, dim), "dominant_emotion": cat,
                     "n": len(g), "r_within": round(r, 4)})
    within = pd.DataFrame(rows)
    within.to_csv(out / "within_category_r.csv", index=False)
    if not within.empty:
        overall_r = {
            "positive": 0.9206, "negative": 0.9196, "calm": 0.7611,
            "aroused": 0.4966, "approach": 0.8647, "avoid": 0.9219,
        }  # from Phase 1 uncalibrated laigai
        for dim, g in within.groupby("dim"):
            med = g["r_within"].median()
            ov = overall_r.get(dim, float("nan"))
            print(f"  {dim:10s}: median within-category r={med:.4f} "
                  f"(overall r={ov:.4f}, Δ={med - ov:+.4f})")

    with open(out / "summary.json", "w") as f:
        json.dump({
            "n_preds": int(len(df)),
            "n_dominant_emotions": int(df["dominant_emotion"].nunique()),
            "n_filename_prefixes": int(df["filename_prefix"].nunique()),
            "discretization_3class_acc": {
                r["dim"]: r["acc_3class"] for _, r in disc.iterrows()
            },
        }, f, indent=2)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pred_dir", default="results/phase1/laigai_zs")
    p.add_argument("--splits_dir", default="data/splits/laigai")
    p.add_argument("--output_dir", default="results/phase2/context_emotion")
    args = p.parse_args()
    main(args)
