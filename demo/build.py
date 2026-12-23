"""Pack the presentation and its data into one portable offline HTML file."""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from climatefinance.engine import Limits, optimize, simulate

root = Path("demo")
data = Path("results")
d = pd.read_csv(data / "projects.csv")
world = gpd.read_file("data/world.geojson")
land = shapely.union_all(world[world.ISO_A3_EH != "ATA"].geometry)
x, y = np.meshgrid(np.arange(-180, 180, 1.35), np.arange(-55, 83, 1.35))
mask = shapely.contains_xy(land, x, y)
dots = np.column_stack([x[mask], y[mask]]).round(2).tolist()
labels = world.set_index("ISO_A3_EH")
countries = []
for k, g in d.groupby("iso_code"):
    row = labels.loc[k]
    countries.append(
        [
            g.country.iloc[0],
            float(row.LABEL_X),
            float(row.LABEL_Y),
            len(g),
            g.income.iloc[0] == "Low income",
        ]
    )
w = pd.read_csv(data / "weights.csv", index_col="ID")
assert np.array_equal(d.ID, w.index)
draws = np.load(data / "Boosting.npy")
design = simulate(d, "Boosting", draws, "Orderly", 384, 10)
for floor in (10, 20, 30, 40):
    w[f"Floor {floor}"] = optimize(
        d, design, Limits(low_income=floor / 100), [[1] * 4]
    )[0]
alloc = w.groupby(d.iso_code.to_numpy()).sum().T
metrics = pd.read_csv(data / "evaluation.csv")
records = {}
for path, g in metrics.groupby("path"):
    r = np.load(data / f"{path}.npz")["returns"] @ w.Balanced.values
    records[path] = {
        "var": float(g.VaR.iloc[0]),
        "points": g[["CVaR", "mean", "tonnes", "social", "efficient"]].values.tolist(),
        "hist": [
            np.histogram(r[:i], bins=np.linspace(-0.30, 0.50, 81))[0].tolist()
            for i in range(128, 8193, 128)
        ],
    }
test = pd.read_csv(data / "estimates.csv").query("year>2022")
payload = {
    "land": dots,
    "countries": countries,
    "weights": alloc.round(7).values.tolist(),
    "names": list(w),
    "paths": records,
    "errors": test[["actual", "Boosting", "Neural"]].values.tolist(),
    "policy": pd.read_csv(data / "policy.csv").to_dict("records"),
    "stability": pd.read_csv(data / "stability.csv")
    .query("portfolio=='Tail'")
    .groupby("n")[["fit", "CVaR"]]
    .mean()
    .values.tolist(),
}
(root / "ClimateFinance.html").write_text(
    (root / "template.html")
    .read_text()
    .replace("/*DATA*/", json.dumps(payload, separators=(",", ":"), allow_nan=False))
)

selected = ["Vietnam", "China", "Tanzania", "Philippines", "Tunisia", "Turkiye"]
by_country = w.groupby(d.country.to_numpy()).sum()
snapshot = {
    "move": float(50 * abs(w.Balanced - w["Neural balanced"]).sum()),
    "countries": [
        [
            name,
            100 * by_country.loc[name, "Balanced"],
            100 * by_country.loc[name, "Neural balanced"],
        ]
        for name in selected
    ],
    "policy": payload["policy"],
}
(root / "Film.html").write_text(
    (root / "white.html").read_text().replace("/*SNAPSHOT*/", json.dumps(snapshot))
)
