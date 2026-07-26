"""Quick-win #2: Does Qwen2-VL replicate the mode-collapse pattern
(mid-class recall 6-9%) that we observed on InternVL3.5?

Discretize both gt and pred into 3 tertile bands per dim, then compute
confusion matrix + per-class recall.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path("/scr/user/lyz9273/LAI-GAI-vlm")
iv = pd.read_csv(ROOT / "results/phase1/laigai_zs/predictions.csv")
qw = pd.read_csv(ROOT / "results/phase4/qwen2vl_laigai/predictions.csv")
dims = ["positive", "negative", "calm", "aroused", "motivated to approach", "motivated to avoid"]


def tertile_recall(df, name):
    rows = []
    for d in dims:
        sub = df[df["dim_name"] == d].dropna(subset=["gt", "pred_mean"])
        if len(sub) < 20:
            continue
        # Discretize GT into low/mid/high tertiles on GT only (keeps band definition fair)
        q1, q2 = sub["gt"].quantile([1/3, 2/3])
        def tert(x): return "low" if x <= q1 else ("mid" if x <= q2 else "high")
        sub = sub.copy()
        sub["gt_band"] = sub["gt"].apply(tert)
        # For preds, use same cut points so "mid" = same scalar range
        sub["pred_band"] = sub["pred_mean"].apply(tert)
        # Per-band recall
        rec = {}
        for band in ["low", "mid", "high"]:
            g = sub[sub["gt_band"] == band]
            rec[band] = (g["pred_band"] == band).mean() if len(g) > 0 else float("nan")
            rec[f"{band}_n"] = len(g)
        rows.append({"model": name, "dim": d, **{k: round(v,3) if isinstance(v,float) else v for k,v in rec.items()}})
    return pd.DataFrame(rows)


iv_res = tertile_recall(iv, "InternVL3.5-8B")
qw_res = tertile_recall(qw, "Qwen2-VL-7B")
out = pd.concat([iv_res, qw_res], ignore_index=True)
out.to_csv(ROOT / "results/phase4/mode_collapse_comparison.csv", index=False)

print("=== Tertile-band recall (low/mid/high). Mode collapse = low mid-band recall. ===\n")
print(out.to_string(index=False))
print()
mid_iv = iv_res["mid"].mean()
mid_qw = qw_res["mid"].mean()
print(f"Mean mid-band recall: InternVL3.5 = {mid_iv:.3f},  Qwen2-VL = {mid_qw:.3f}")
print(f"If both << 0.33 (chance), mode collapse replicates across models.")
