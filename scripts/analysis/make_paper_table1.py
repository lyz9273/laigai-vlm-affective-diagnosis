"""
Generate paper Table 1: main results across 3 datasets, all dimensions,
uncal / global_iso / context_oracle / context_predicted (closed-loop, LAI-GAI only)
with 5-fold CV mean ± std.

Sources:
  - LAI-GAI oracle: results/phase1/context_calibration_cv/cv_results.csv
  - LAI-GAI closed-loop: results/phase2/closed_loop_calibration/closed_loop_cv.csv
  - IAPS/NAPS: results/phase2/quadrant_analysis/quadrant_calibration_cv.csv
"""
from pathlib import Path

import pandas as pd


def load():
    rows = []
    laigai = pd.read_csv("/scr/user/lyz9273/LAI-GAI-vlm/results/phase1/context_calibration_cv/cv_results.csv")
    for _, r in laigai.iterrows():
        rows.append({
            "dataset": "LAI-GAI",
            "dim": {"motivated to approach": "approach", "motivated to avoid": "avoid"}.get(r["dim"], r["dim"]),
            "method": r["method"],
            "r_mean": r["r_mean"], "r_std": r["r_std"],
            "mae_mean": r["mae_mean"], "mae_std": r["mae_std"],
        })

    # Closed-loop adds context_iso_predicted; also overwrites context_iso with oracle form
    closed = pd.read_csv("/scr/user/lyz9273/LAI-GAI-vlm/results/phase2/closed_loop_calibration/closed_loop_cv.csv")
    for _, r in closed.iterrows():
        if r["method"] != "context_iso_predicted":
            continue
        rows.append({
            "dataset": "LAI-GAI",
            "dim": {"motivated to approach": "approach", "motivated to avoid": "avoid"}.get(r["dim"], r["dim"]),
            "method": "context_iso_predicted",
            "r_mean": r["r_mean"], "r_std": r["r_std"],
            "mae_mean": r["mae_mean"], "mae_std": r["mae_std"],
        })

    iapsnaps = pd.read_csv("/scr/user/lyz9273/LAI-GAI-vlm/results/phase2/quadrant_analysis/quadrant_calibration_cv.csv")
    for _, r in iapsnaps.iterrows():
        rows.append({
            "dataset": r["dataset"].upper(),
            "dim": r["dim"],
            "method": r["method"].replace("quadrant_iso", "context_iso"),
            "r_mean": r["r_mean"], "r_std": r["r_std"],
            "mae_mean": r["mae_mean"], "mae_std": r["mae_std"],
        })
    return pd.DataFrame(rows)


def make_markdown(df):
    lines = []
    lines.append("| Dataset | Dim | uncal r | global r | **ctx-oracle r** | ctx-pred r | uncal MAE | global MAE | **ctx-oracle MAE** | ctx-pred MAE |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for (ds, dim), g in df.groupby(["dataset", "dim"]):
        vals = {row["method"]: row for _, row in g.iterrows()}
        if not {"uncal", "global_iso", "context_iso"} <= set(vals.keys()):
            continue
        cells = [ds, dim]
        def fmt(m, bold=False):
            if m not in vals:
                return "—"
            v = vals[m]
            s = f"{v['r_mean']:.3f} ± {v['r_std']:.3f}"
            return f"**{s}**" if bold else s
        def fmt_mae(m, bold=False):
            if m not in vals:
                return "—"
            v = vals[m]
            s = f"{v['mae_mean']:.3f} ± {v['mae_std']:.3f}"
            return f"**{s}**" if bold else s
        cells.append(fmt("uncal"))
        cells.append(fmt("global_iso"))
        cells.append(fmt("context_iso", bold=True))
        cells.append(fmt("context_iso_predicted"))
        cells.append(fmt_mae("uncal"))
        cells.append(fmt_mae("global_iso"))
        cells.append(fmt_mae("context_iso", bold=True))
        cells.append(fmt_mae("context_iso_predicted"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def make_latex(df):
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Main results: zero-shot InternVL3.5-8B on three affective datasets. "
        r"\emph{uncal} = raw VLM predictions. \emph{global} = dimension-level isotonic regression. "
        r"\emph{ctx-oracle} = per-category isotonic with true category (LAI-GAI dominant emotion, 12-way; "
        r"IAPS/NAPS valence-arousal quadrant, 4-way). \emph{ctx-pred} = closed-loop variant that uses "
        r"the VLM-classified category (LAI-GAI only; top-1 accuracy 64.8\%). 5-fold CV mean $\pm$ std.}",
        r"\label{tab:main}",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"Dataset & Dim & \multicolumn{4}{c}{Pearson $r$ $\uparrow$} & \multicolumn{4}{c}{MAE $\downarrow$} \\",
        r"\cmidrule(lr){3-6} \cmidrule(lr){7-10}",
        r" &  & uncal & global & ctx-oracle & ctx-pred & uncal & global & ctx-oracle & ctx-pred \\",
        r"\midrule",
    ]
    last_ds = None
    for (ds, dim), g in df.groupby(["dataset", "dim"]):
        vals = {r["method"]: r for _, r in g.iterrows()}
        if not {"uncal", "global_iso", "context_iso"} <= set(vals.keys()):
            continue
        ds_label = ds if ds != last_ds else ""
        last_ds = ds
        row = [ds_label, dim.replace("_", " ")]
        for m in ("uncal", "global_iso", "context_iso", "context_iso_predicted"):
            if m not in vals:
                row.append("--")
            else:
                r = vals[m]["r_mean"]
                row.append(f"\\textbf{{{r:.3f}}}" if m == "context_iso" else f"{r:.3f}")
        for m in ("uncal", "global_iso", "context_iso", "context_iso_predicted"):
            if m not in vals:
                row.append("--")
            else:
                mae = vals[m]["mae_mean"]
                row.append(f"\\textbf{{{mae:.3f}}}" if m == "context_iso" else f"{mae:.3f}")
        lines.append(" & ".join(row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    return "\n".join(lines)


def main():
    df = load()
    out = Path("/scr/user/lyz9273/LAI-GAI-vlm/results/tables")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "table1_main_results.csv", index=False)

    md = make_markdown(df)
    (out / "table1_main_results.md").write_text(md)

    tex = make_latex(df)
    (out / "table1_main_results.tex").write_text(tex)

    print("=" * 80)
    print("PAPER TABLE 1 (main results)")
    print("=" * 80)
    print(md)
    print(f"\nSaved csv/md/tex to {out}")


if __name__ == "__main__":
    main()
