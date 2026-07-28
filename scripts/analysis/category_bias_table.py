#!/usr/bin/env python3
"""Category-conditional bias: full category x dimension table with CIs and BH.

The manuscript's first contribution — category-conditional mean bias — was
supported by only two point estimates (excitement/aroused, anger/positive). This
produces the complete evidence table the reviewer asked for.

Bias convention is `pred - gt` throughout, matching
results/phase1/bias_analysis/bias_summary.csv. A positive value means the model
rates the image higher than the human raters did.

Outputs
    results/phase1/bias_analysis/category_bias_full.csv
    results/phase1/bias_analysis/category_bias_table.tex
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/scr/user/lyz9273/LAI-GAI-vlm")
OUT = ROOT / "results/phase1/bias_analysis"
N_BOOT = 10_000
SEED = 42
MIN_N = 10          # matches the 11 "sufficiently populated" categories in the text

EMOTIONS = ["amusement", "awe", "anger", "attachment_love", "craving", "disgust",
            "excitement", "fear", "joy", "neutral", "nurturant_love", "sadness"]
DIMS = ["positive", "negative", "calm", "aroused",
        "motivated to approach", "motivated to avoid"]


def load() -> pd.DataFrame:
    sp = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / "data/splits/laigai/*.csv"))])
    sp = sp[sp.dataset_name == "laigai"].drop_duplicates(subset=["image_path"])
    sp["dominant"] = (sp[[f"{e}_mean" for e in EMOTIONS]]
                      .idxmax(axis=1).str.replace("_mean", "", regex=False))
    pred = pd.read_csv(ROOT / "results/phase1/laigai_zs/predictions.csv")
    df = pred.merge(sp[["image_path", "dominant"]], on="image_path", how="left")
    # `gt` collides with DataFrame.gt, so pull arrays out explicitly.
    df["bias"] = df["pred_mean"].to_numpy() - df["gt"].to_numpy()
    return df


def boot_ci(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """Percentile CI for the mean, plus a two-sided bootstrap p-value for mean=0."""
    n = len(x)
    means = rng.choice(x, (N_BOOT, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    # p: proportion of resampled means on the other side of zero, doubled.
    centred = means - means.mean()
    p = 2 * min((centred >= abs(x.mean())).mean(), (centred <= -abs(x.mean())).mean())
    return float(lo), float(hi), float(min(1.0, p))


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    prev = 1.0
    for rank, idx in enumerate(reversed(order), start=1):
        prev = min(prev, p[idx] * n / (n - rank + 1))
        adj[idx] = prev
    return adj


def main() -> None:
    df = load()
    rng = np.random.default_rng(SEED)

    counts = df.groupby("dominant")["image_path"].nunique()
    keep = sorted(counts[counts >= MIN_N].index)
    print(f"{len(keep)} categories with >= {MIN_N} images "
          f"(dropped: {sorted(set(counts.index) - set(keep))})\n")

    rows = []
    for cat in keep:
        for dim in DIMS:
            s = df[(df.dominant == cat) & (df.dim_name == dim)]
            if s.empty:
                continue
            b = s["bias"].to_numpy()
            lo, hi, p = boot_ci(b, rng)
            rows.append({
                "category": cat, "dimension": dim, "n": len(b),
                "mean_bias": b.mean(), "ci_lo": lo, "ci_hi": hi,
                "mae": np.abs(b).mean(), "p_raw": p,
                "gt_mean": s["gt"].mean(), "pred_mean": s["pred_mean"].mean(),
            })

    out = pd.DataFrame(rows)
    out["p_bh"] = bh(out["p_raw"].to_numpy())
    out["sig"] = out["p_bh"] < 0.05
    out.to_csv(OUT / "category_bias_full.csv", index=False)

    print(f"{len(out)} category x dimension cells; "
          f"{out.sig.sum()} significant after BH correction\n")
    print("largest absolute biases:")
    for _, r in out.reindex(out.mean_bias.abs().sort_values(ascending=False).index).head(8).iterrows():
        star = "*" if r.sig else " "
        print(f"  {star} {r.category:16s} {r.dimension:22s} "
              f"{r.mean_bias:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]  n={int(r.n):3d}")

    # Wide bias matrix for the manuscript table.
    piv = out.pivot(index="category", columns="dimension", values="mean_bias")[DIMS]
    sig = out.pivot(index="category", columns="dimension", values="sig")[DIMS]
    n = out.groupby("category")["n"].max()

    short = {"positive": "Pos", "negative": "Neg", "calm": "Calm", "aroused": "Aro",
             "motivated to approach": "App", "motivated to avoid": "Avo"}
    lines = [
        r"\begin{table}[!ht]", r"\centering",
        r"\caption{Category-conditional mean bias on LAI-GAI (InternVL3.5-8B, "
        # Bolding follows `sig`, which is BH-adjusted p < 0.05. The intervals are
        # plain percentile intervals and carry no multiplicity correction, so
        # describing the bolding as a CI criterion would misstate the test and
        # would not reproduce: 54 cells pass BH, 52 have a CI excluding zero.
        r"zero-shot). Cells give mean signed bias (model $-$ human) for each "
        r"dominant emotion category and affective dimension. Bold marks cells "
        r"with Benjamini--Hochberg-adjusted $p < 0.05$ across all "
        f"{len(out)} cells. Unadjusted 95\\% bootstrap intervals and adjusted "
        r"$p$-values are reported in Supplementary Table A.19.}",
        r"\label{tab:category-bias}", r"\begin{tabular}{l r " + "r " * len(DIMS) + r"}",
        r"\toprule",
        "Dominant emotion & $n$ & " + " & ".join(short[d] for d in DIMS) + r" \\",
        r"\midrule",
    ]
    for cat in piv.index:
        cells = []
        for d in DIMS:
            v = piv.loc[cat, d]
            txt = f"{v:+.2f}".replace("-", "$-$")
            cells.append(rf"\textbf{{{txt}}}" if sig.loc[cat, d] else txt)
        lines.append(f"{cat.replace('_', ' ')} & {int(n[cat])} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "category_bias_table.tex").write_text("\n".join(lines))

    print(f"\nwrote {OUT/'category_bias_full.csv'}")
    print(f"wrote {OUT/'category_bias_table.tex'}")

    print("\nmanuscript anchor check:")
    for cat, dim, want in [("excitement", "aroused", "+3.47"),
                           ("anger", "positive", "+2.09")]:
        r = out[(out.category == cat) & (out.dimension == dim)].iloc[0]
        print(f"  {cat} x {dim}: {r.mean_bias:+.3f} "
              f"[{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]  vs {want}")


if __name__ == "__main__":
    main()
