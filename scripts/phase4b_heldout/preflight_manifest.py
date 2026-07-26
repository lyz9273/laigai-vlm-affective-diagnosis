"""S1 preflight: verify the seed=42 480/367 split matches the paper's original 480,
then emit locked manifests + audit for the held-out experiment.

Preconditions probed:
  1. Loader (splits/{train,val,test}) returns 847 unique LAI-GAI images.
  2. df.sample(n=480, random_state=42) reproduces the paths in phase1 predictions.
  3. Complement is exactly 367 with zero overlap.
  4. Every held-out image has 6 human-rated dimensions available.

Outputs (results/heldout/manifests/):
  original_480.csv       — 480 rows, same paths as phase1 predictions
  heldout_367.csv        — 367 rows, disjoint complement
  category_counts.csv    — target_emotion × subset counts
  manifest_audit.json    — hashes, counts, overlap check
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SPLITS = REPO / "data/splits/laigai"
RAW_LAIGAI = Path("/scr/user/lyz9273/LAI-GAI/data/raw/laigai_real.csv")
PHASE1_PRED = REPO / "results/phase1/laigai_zs/predictions.csv"
OUT_DIR = REPO / "results/heldout/manifests"


def load_full_laigai() -> pd.DataFrame:
    """Merge splits (for the exact path set the paper uses) with raw
    (for target_emotion / discrete-emotion columns splits lacks)."""
    parts = []
    for split in ("train", "val", "test"):
        p = SPLITS / f"{split}.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(subset=["image_path"]).reset_index(drop=True)
    df = df[df["dataset_name"] == "laigai"].reset_index(drop=True)

    # Merge target_emotion + auxiliary columns from raw
    raw = pd.read_csv(RAW_LAIGAI)
    # Pull target_emotion, rater count n, and per-dim within-image SD columns
    # (needed for reliability audit + per-image human variance analyses).
    std_cols = [c for c in raw.columns if c.endswith("_std")]
    wanted = ["target_emotion", "title", "prompt", "n"] + std_cols
    raw_cols = ["sample_id"] + [c for c in wanted if c in raw.columns and c not in df.columns]
    df = df.merge(raw[raw_cols].drop_duplicates("sample_id"),
                  on="sample_id", how="left", suffixes=("", "_raw"))
    return df


def sha256_of_df(df: pd.DataFrame, cols=("image_path",)) -> str:
    h = hashlib.sha256()
    for v in df[list(cols)].sort_values(list(cols)).itertuples(index=False):
        h.update(str(v).encode())
    return h.hexdigest()


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    audit: dict = {}

    # 1. Full loader
    full = load_full_laigai()
    audit["full_n"] = len(full)
    if len(full) != 847:
        print(f"[FAIL] loader returned {len(full)} rows, expected 847", file=sys.stderr)
        return 1
    print(f"[OK] full loader: {len(full)} rows")

    # 2. Seed=42 sample
    original_480 = full.sample(n=480, random_state=42).reset_index(drop=True)
    audit["original_480_n"] = len(original_480)

    # 3. Cross-check with phase1 predictions
    pred = pd.read_csv(PHASE1_PRED)
    phase1_paths = set(pred["image_path"].unique())
    seed_paths = set(original_480["image_path"])
    overlap = phase1_paths & seed_paths
    audit["phase1_unique_paths"] = len(phase1_paths)
    audit["seed42_480_paths_recovered"] = len(overlap)
    audit["path_mismatch_seed42_vs_phase1"] = len(seed_paths - phase1_paths)

    if phase1_paths != seed_paths:
        print(f"[WARN] seed=42 reconstruction differs from phase1 predictions "
              f"(overlap={len(overlap)}/{len(phase1_paths)})")
        # Use phase1 paths as source of truth (they are what the paper actually reports)
        original_480 = full[full["image_path"].isin(phase1_paths)].reset_index(drop=True)
        audit["original_480_source"] = "phase1_predictions_paths"
        if len(original_480) != len(phase1_paths):
            print(f"[FAIL] phase1 has {len(phase1_paths)} paths, "
                  f"but only {len(original_480)} match the full loader",
                  file=sys.stderr)
            return 2
    else:
        audit["original_480_source"] = "seed42_reconstruction"
    print(f"[OK] original_480: {len(original_480)} rows, source={audit['original_480_source']}")

    # 4. Held-out = complement
    heldout_367 = full[~full["image_path"].isin(original_480["image_path"])].reset_index(drop=True)
    audit["heldout_367_n"] = len(heldout_367)
    audit["union_n"] = len(pd.concat([original_480, heldout_367]).drop_duplicates("image_path"))
    audit["overlap_n"] = int(
        (set(original_480["image_path"]) & set(heldout_367["image_path"])).__len__()
    )

    if audit["overlap_n"] != 0:
        print(f"[FAIL] overlap between original and held-out: {audit['overlap_n']}",
              file=sys.stderr)
        return 3
    if audit["union_n"] != 847:
        print(f"[FAIL] union != 847: {audit['union_n']}", file=sys.stderr)
        return 4
    print(f"[OK] held-out: {len(heldout_367)} rows, zero overlap, union=847")

    # 5. Verify 6 dimensions present on held-out
    dim_cols = ["positive_mean", "negative_mean", "calm_mean", "aroused_mean",
                "approach_mean", "avoid_mean"]
    missing_dim = {c: int(heldout_367[c].isna().sum()) for c in dim_cols
                   if c in heldout_367.columns}
    audit["heldout_missing_per_dim"] = missing_dim
    print(f"[OK] held-out dim completeness: {missing_dim}")

    # 6. Category counts (12 target emotions)
    cat_col = "target_emotion"
    if cat_col in full.columns:
        cats = pd.DataFrame({
            "target_emotion": sorted(full[cat_col].dropna().unique()),
        }).set_index("target_emotion")
        cats["original_480"] = original_480[cat_col].value_counts()
        cats["heldout_367"] = heldout_367[cat_col].value_counts()
        cats = cats.fillna(0).astype(int)
        cats.to_csv(OUT_DIR / "category_counts.csv")
        audit["category_counts"] = cats.to_dict()
        print(f"[OK] category counts written")

    # 7. Emit manifests
    keep_cols = ["image_path", "sample_id", "target_emotion",
                 "positive_mean", "negative_mean", "calm_mean",
                 "aroused_mean", "approach_mean", "avoid_mean"]
    for c in list(keep_cols):
        if c not in original_480.columns:
            keep_cols.remove(c)

    original_480[keep_cols].to_csv(OUT_DIR / "original_480.csv", index=False)
    heldout_367[keep_cols].to_csv(OUT_DIR / "heldout_367.csv", index=False)
    audit["original_480_hash"] = sha256_of_df(original_480)
    audit["heldout_367_hash"] = sha256_of_df(heldout_367)

    with (OUT_DIR / "manifest_audit.json").open("w") as f:
        json.dump(audit, f, indent=2, default=str)

    print(f"\n[DONE] manifests written to {OUT_DIR}")
    print(f"  original_480.csv  ({len(original_480)} rows)")
    print(f"  heldout_367.csv   ({len(heldout_367)} rows)")
    print(f"  category_counts.csv")
    print(f"  manifest_audit.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
