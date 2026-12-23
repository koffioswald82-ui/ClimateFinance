"""Generate the transfer table from the project-level holdout study."""

from pathlib import Path

import pandas as pd

names = {
    "AFR": "Sub-Saharan Africa",
    "EAP": "East Asia and Pacific",
    "ECA": "Europe and Central Asia",
    "LAC": "Latin America and Caribbean",
    "MENA": "Middle East and North Africa",
    "SAR": "South Asia",
}
data = pd.read_csv("results/transfer.csv", dtype={"fold": str})
lines = []
for axis, label in [("time", "Annual"), ("region", "Regional")]:
    if lines:
        lines.append(r"\midrule")
    for row in data[data.axis == axis].itertuples():
        name = names.get(row.fold, row.fold)
        if name == "pooled":
            name = r"\textit{" + label + " folds pooled}"
        lines.append(
            f"{name}&{row.n}&{row.Boosting_mae:.3f}&{row.Neural_mae:.3f}&"
            f"{100 * row.Boosting_coverage:.1f}\\%&{100 * row.Neural_coverage:.1f}\\%"
            + r"\\"
        )
lines.append(r"\bottomrule")
Path("paper/transfer.tex").write_text("\n".join(lines) + "\n")
