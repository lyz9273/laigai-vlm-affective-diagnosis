"""
Phase 3.1 preliminary analysis: parse 10 completed conditions from
cancelled job 343450 stdout log, analyze factor effects within the
affective_scientist system role. Full analysis waits for cont job 344079.
"""
import re
from pathlib import Path

import pandas as pd

LOG = Path("/scr/user/lyz9273/LAI-GAI-vlm/results/logs/p3_ablation_343450.out")
OUT = Path("/scr/user/lyz9273/LAI-GAI-vlm/results/phase3/prompt_ablation_preliminary")
OUT.mkdir(parents=True, exist_ok=True)

text = LOG.read_text()
pattern = re.compile(
    r"\[(\d+)/\d+\] (\w+)__(\w+)__(\w+)__(\w+)\s+"
    r".*?→ avg_r=([0-9.]+) avg_mae=([0-9.]+) parse_fail=(\d+)",
    re.DOTALL,
)
rows = []
for m in pattern.finditer(text):
    rows.append({
        "idx": int(m.group(1)),
        "system_role": m.group(2),
        "definition": m.group(3),
        "output_format": m.group(4),
        "scale_anchor": m.group(5),
        "avg_r": float(m.group(6)),
        "avg_mae": float(m.group(7)),
        "parse_fail": int(m.group(8)),
    })
df = pd.DataFrame(rows)
print(f"Parsed {len(df)} completed conditions")
df.to_csv(OUT / "partial_results.csv", index=False)

print("\n" + "=" * 70)
print("FACTOR EFFECTS (affective_scientist only, 10 conditions)")
print("=" * 70)

for factor in ["definition", "output_format", "scale_anchor"]:
    print(f"\n  {factor}:")
    for val, g in df.groupby(factor):
        print(f"    {val:15s}: n={len(g)} avg_r={g['avg_r'].mean():.4f} "
              f"avg_mae={g['avg_mae'].mean():.4f} "
              f"parse_fail={g['parse_fail'].sum()}")

# Paired comparisons: for each (definition, output_format), compare anchors
print("\n" + "=" * 70)
print("PAIRED EFFECT OF SCALE ANCHOR (within matched def+format)")
print("=" * 70)
for (d, f), g in df.groupby(["definition", "output_format"]):
    if len(g) == 2:
        a = g[g["scale_anchor"] == "numeric_only"].iloc[0]
        b = g[g["scale_anchor"] == "with_anchors"].iloc[0]
        print(f"  {d}/{f}: "
              f"r {a['avg_r']:.3f}→{b['avg_r']:.3f} ({b['avg_r']-a['avg_r']:+.3f}), "
              f"mae {a['avg_mae']:.3f}→{b['avg_mae']:.3f} ({b['avg_mae']-a['avg_mae']:+.3f})")

print(f"\nSaved to {OUT}")
