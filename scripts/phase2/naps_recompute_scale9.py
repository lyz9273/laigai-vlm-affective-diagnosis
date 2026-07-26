"""Recompute the NAPS row of the cross-dataset calibration table on the 1-9 scale.

NAPS norms are collected on the 1-9 SAM scale, like IAPS. Four places in the
pipeline treated NAPS as 1-7:

    scripts/phase1/eval_save_predictions.py   prompting scale      (fixed)
    scripts/phase1/calibrate.py:98            scale_max for clip
    scripts/phase2/iaps_naps_quadrant_analysis.py:158   ("naps", 7)
    scripts/phase4/qwen2vl_diagnosis.py       DATASET_CONFIG

Prompting on 1-7 capped predictions at 7.00 while ground truth runs to 8.54, so
MAE was inflated and the apparent negative bias was largely an artefact of the
range mismatch. Calibrating with y_max=7 then compounded it, because an isotonic
map bounded at 7 cannot reach the upper part of the target range; conversely the
calibrated numbers flattered calibration, since fitting the map silently absorbs
the scale error and charges the gain to "calibration".

Pearson r is invariant to positive linear rescaling and is therefore unaffected,
which is why every correlation-based conclusion in the manuscript stands.

This reruns the identical protocol -- 5-fold CV, global isotonic, per-quadrant
isotonic keyed on median splits of ground-truth valence and arousal -- against
predictions generated on the native 1-9 scale, and prints old against new.

Output: results/phase2/naps_scale9_table3.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.isotonic import IsotonicRegression

ROOT = Path("/scr/user/lyz9273/LAI-GAI-vlm")
OUT = ROOT / "results/phase2/naps_scale9_table3.csv"
N_FOLDS, SEEDS = 5, range(5)
MIN_Q = 5   # quadrant needs enough training points to fit its own map

# What the submitted manuscript reports, for side-by-side comparison.
PUBLISHED = {
    "emotional arousal": {"r_uncal": 0.554, "r_global": 0.584, "r_oracle": 0.876,
                          "mae_uncal": 1.396, "mae_global": 0.673, "mae_oracle": 0.394},
    "emotional valence": {"r_uncal": 0.832, "r_global": 0.843, "r_oracle": 0.918,
                          "mae_uncal": 1.397, "mae_global": 0.673, "mae_oracle": 0.515},
}


def quadrant(v, a, v_med, a_med):
    return ("HV" if v >= v_med else "LV") + "-" + ("HA" if a >= a_med else "LA")


def ev(gt, pr):
    r = float(pearsonr(gt, pr)[0]) if np.std(gt) > 0 and np.std(pr) > 0 else np.nan
    return r, float(np.mean(np.abs(pr - gt)))


def load(pred_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(pred_dir / "predictions.csv")
    v = df[df.dim_name == "emotional valence"][["image_path", "gt", "pred_mean"]].rename(
        columns={"gt": "v_gt", "pred_mean": "v_pred"})
    a = df[df.dim_name == "emotional arousal"][["image_path", "gt", "pred_mean"]].rename(
        columns={"gt": "a_gt", "pred_mean": "a_pred"})
    img = v.merge(a, on="image_path", how="inner")
    img["quadrant"] = [quadrant(r.v_gt, r.a_gt, img.v_gt.median(), img.a_gt.median())
                       for r in img.itertuples()]
    return img


def run(img: pd.DataFrame, scale_max: int) -> dict:
    """5-fold CV over uncalibrated, global isotonic and per-quadrant isotonic."""
    res = {}
    for dim, gt_c, pr_c in [("emotional valence", "v_gt", "v_pred"),
                            ("emotional arousal", "a_gt", "a_pred")]:
        acc = {m: {"r": [], "mae": []} for m in ("uncal", "global", "oracle")}
        for seed in SEEDS:
            idx = np.arange(len(img))
            np.random.default_rng(seed).shuffle(idx)
            for fold in np.array_split(idx, N_FOLDS):
                te = img.iloc[fold]
                tr = img.iloc[np.setdiff1d(idx, fold)]
                g_tr, p_tr = tr[gt_c].to_numpy(), tr[pr_c].to_numpy()
                g_te, p_te = te[gt_c].to_numpy(), te[pr_c].to_numpy()

                r, m = ev(g_te, p_te)
                acc["uncal"]["r"].append(r); acc["uncal"]["mae"].append(m)

                ir = IsotonicRegression(y_min=1, y_max=scale_max,
                                        out_of_bounds="clip").fit(p_tr, g_tr)
                r, m = ev(g_te, np.clip(ir.predict(p_te), 1, scale_max))
                acc["global"]["r"].append(r); acc["global"]["mae"].append(m)

                cal = p_te.copy()
                q_tr, q_te = tr["quadrant"].to_numpy(), te["quadrant"].to_numpy()
                for q in np.unique(q_te):
                    sel = q_tr == q
                    ir_q = (IsotonicRegression(y_min=1, y_max=scale_max, out_of_bounds="clip")
                            .fit(p_tr[sel], g_tr[sel])) if sel.sum() >= MIN_Q else ir
                    cal[q_te == q] = ir_q.predict(p_te[q_te == q])
                r, m = ev(g_te, np.clip(cal, 1, scale_max))
                acc["oracle"]["r"].append(r); acc["oracle"]["mae"].append(m)

        res[dim] = {f"{k}_{meth}": float(np.mean(acc[meth][k]))
                    for meth in acc for k in ("r", "mae")}
    return res


def main() -> None:
    old = run(load(ROOT / "results/phase1/naps_zs"), scale_max=7)
    new = run(load(ROOT / "results/phase1/naps_zs_scale9"), scale_max=9)

    print("NAPS, cross-dataset calibration table (Table 3)\n")
    print(f"{'dimension':20s} {'metric':12s} {'published':>10s} "
          f"{'reproduced':>11s} {'corrected':>10s} {'change':>9s}")
    rows = []
    for dim in ("emotional arousal", "emotional valence"):
        for metric in ("r_uncal", "r_global", "r_oracle",
                       "mae_uncal", "mae_global", "mae_oracle"):
            pub = PUBLISHED[dim][metric]
            rep, cor = old[dim][metric], new[dim][metric]
            print(f"{dim:20s} {metric:12s} {pub:10.3f} {rep:11.3f} {cor:10.3f} "
                  f"{cor-pub:+9.3f}")
            rows.append({"dimension": dim, "metric": metric, "published": pub,
                         "reproduced_scale7": rep, "corrected_scale9": cor,
                         "change_vs_published": cor - pub})
        print()

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)

    r_rows = df[df.metric.str.startswith("r_")]
    mae_rows = df[df.metric.str.startswith("mae_")]
    print(f"correlations: max |change| = {r_rows.change_vs_published.abs().max():.3f}")
    print(f"MAE:          max |change| = {mae_rows.change_vs_published.abs().max():.3f}")
    print("\nProposed replacement rows for Table 3 "
          "(uncal / global / oracle, r then MAE):")
    for dim, short in (("emotional arousal", "arousal"), ("emotional valence", "valence")):
        d = new[dim]
        print(f"NAPS & {short} & {d['r_uncal']:.3f} & {d['r_global']:.3f} & "
              f"{d['r_oracle']:.3f} & - & {d['mae_uncal']:.3f} & "
              f"{d['mae_global']:.3f} & {d['mae_oracle']:.3f} & - \\\\")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
