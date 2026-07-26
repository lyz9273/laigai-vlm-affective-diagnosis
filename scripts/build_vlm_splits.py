"""
Build VLM project splits by merging full emotion labels into existing splits.

LAI-GAI splits gain: 12 discrete emotion columns + 6 continuous dimension columns
IAPS/NAPS splits: only valence/arousal available (unchanged)
OASIS test: only valence/arousal available (unchanged)

Output: data/splits/ directory mirroring parent project structure,
        with full labels for LAI-GAI samples.

Usage:
    python build_vlm_splits.py
"""
from __future__ import annotations

from pathlib import Path
import shutil

import pandas as pd

PARENT_SPLITS = Path("/scr/user/lyz9273/LAI-GAI/data/splits")
LAIGAI_REAL   = Path("/scr/user/lyz9273/LAI-GAI/data/raw/laigai_real.csv")
OUT_DIR       = Path("/scr/user/lyz9273/LAI-GAI-vlm/data/splits")

# Columns to merge from laigai_real.csv
DISCRETE_EMOTIONS = [
    "amusement_mean", "awe_mean", "anger_mean", "attachment_love_mean",
    "craving_mean", "disgust_mean", "excitement_mean", "fear_mean",
    "joy_mean", "neutral_mean", "nurturant_love_mean", "sadness_mean",
]
CONTINUOUS_DIMS = [
    "positive_mean", "negative_mean", "aroused_mean",
    "calm_mean", "approach_mean", "avoid_mean",
]
EXTRA_COLS = DISCRETE_EMOTIONS + CONTINUOUS_DIMS


def merge_laigai_labels(df: pd.DataFrame, laigai_real: pd.DataFrame) -> pd.DataFrame:
    """Merge full emotion labels for LAI-GAI rows; NaN for other datasets."""
    laigai_mask = df["dataset_name"] == "laigai"
    if not laigai_mask.any():
        # No LAI-GAI rows — add empty columns for schema consistency
        for col in EXTRA_COLS:
            df[col] = float("nan")
        return df

    # Merge only LAI-GAI rows
    laigai_rows = df[laigai_mask].merge(
        laigai_real[["sample_id"] + EXTRA_COLS],
        on="sample_id",
        how="left",
    )
    other_rows = df[~laigai_mask].copy()
    for col in EXTRA_COLS:
        other_rows[col] = float("nan")

    merged = pd.concat([laigai_rows, other_rows], ignore_index=True)
    # Restore original order
    merged = merged.set_index("sample_id").reindex(df["sample_id"]).reset_index()
    return merged


def process_condition(condition: str, laigai_real: pd.DataFrame) -> None:
    src_dir = PARENT_SPLITS / condition
    if not src_dir.exists():
        return
    out_cond = OUT_DIR / condition
    out_cond.mkdir(parents=True, exist_ok=True)

    for split_file in ["train.csv", "val.csv", "test.csv"]:
        src = src_dir / split_file
        if not src.exists():
            continue
        df = pd.read_csv(src)
        df = merge_laigai_labels(df, laigai_real)
        out_path = out_cond / split_file
        df.to_csv(out_path, index=False)
        print(f"  {condition}/{split_file}: {len(df)} rows, "
              f"laigai_with_labels={df['positive_mean'].notna().sum()}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Also copy the standalone test.csv (OASIS) from parent
    for standalone in ["test.csv"]:
        src = PARENT_SPLITS / standalone
        if src.exists():
            shutil.copy(src, OUT_DIR / standalone)
            print(f"Copied {standalone}")

    laigai_real = pd.read_csv(LAIGAI_REAL)
    print(f"Loaded laigai_real: {len(laigai_real)} rows")

    # Priority conditions
    priority_conditions = ["laigai", "iaps", "naps", "laigai_iaps_mixed", "laigai_naps_mixed"]
    for cond in priority_conditions:
        process_condition(cond, laigai_real)

    print("\nDone. Splits written to:", OUT_DIR)
    print("\nLabel coverage summary:")
    for cond in priority_conditions:
        t = OUT_DIR / cond / "train.csv"
        if t.exists():
            df = pd.read_csv(t)
            has_ext = df["positive_mean"].notna().sum() if "positive_mean" in df.columns else 0
            print(f"  {cond}/train: {len(df)} rows, {has_ext} with full emotion labels")


if __name__ == "__main__":
    main()
