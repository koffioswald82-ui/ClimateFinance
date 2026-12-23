"""Chronological and regional validation using the original model specifications."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results")


def folds(d):
    for year in range(2021, 2025):
        yield "time", str(year), d.year <= year - 2, d.year == year - 1, d.year == year
    for region in sorted(d.loc[d.year >= 2023, "Region"].unique()):
        target = d.Region == region
        # Also exclude historical records of any economy whose region changed.
        source = ~target & ~d.country.isin(d.loc[target, "country"])
        yield (
            "region",
            region,
            source & (d.year <= 2021),
            source & (d.year == 2022),
            target & (d.year >= 2023),
        )


def validate(d):
    from .learn import correction, forecast

    parts = []
    y = np.log(d.actual.to_numpy())
    for kind, label, fit, cal, test in folds(d):
        fit, cal, test = (m.to_numpy().copy() for m in (fit, cal, test))
        forecasts = forecast(d, fit, cal)
        part = d.loc[test, ["ID", "country", "Region", "year", "tech", "actual"]].copy()
        part["axis"] = kind
        part["fold"] = label
        part["fit_n"] = fit.sum()
        part["cal_n"] = cal.sum()
        for model in ["Boosting", "Neural"]:
            p = forecasts[model]
            delta = correction(p, y, cal)
            part[model] = np.exp(p[test, 1])
            part[model + "_covered"] = (p[test, 0] - delta <= y[test]) & (
                y[test] <= p[test, 2] + delta
            )
        parts.append(part)
        print(kind, label, len(part), flush=True)
    return pd.concat(parts, ignore_index=True)


def country_interval(d, seed=73, repeats=10000):
    """Paired project MAE gap, with entire countries resampled and fits fixed."""
    gap = abs(d.actual - d.Neural) - abs(d.actual - d.Boosting)
    clusters = gap.groupby(d.country, sort=True).agg(["sum", "size"]).to_numpy()
    idx = np.random.default_rng(seed).integers(
        len(clusters), size=(repeats, len(clusters))
    )
    sums, counts = clusters[idx].sum(axis=1).T
    return np.quantile(sums / counts, [0.025, 0.975])


def decomposition():
    """Swap one input at a time, keeping common random numbers and limits."""
    from .engine import Limits, optimize, simulate

    d = pd.read_csv(OUT / "projects.csv")
    archived = pd.read_csv(OUT / "weights.csv").set_index("ID").loc[d.ID]
    rows = []
    for median in ["Boosting", "Neural"]:
        for residual in ["Boosting", "Neural"]:
            sim = simulate(
                d, median, np.load(OUT / f"{residual}.npy"), "Orderly", 384, 10
            )
            weights = optimize(d, sim, Limits(), [[1] * 4])[0]
            if median == residual:
                col = "Balanced" if median == "Boosting" else "Neural balanced"
                np.testing.assert_allclose(weights, archived[col], atol=1e-5)
            row = {
                "median": median,
                "residual": residual,
                "reallocated_usd_m": 50
                * abs(weights - archived.Balanced.to_numpy()).sum(),
                "project_11879_usd_m": 100 * weights[d.ID == 11879].sum(),
            }
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(rows):
    results = []
    for axis, group in rows.groupby("axis"):
        for fold, d in [*group.groupby("fold"), ("pooled", group)]:
            row = {
                "axis": axis,
                "fold": fold,
                "n": len(d),
                "countries": d.country.nunique(),
            }
            for key in ["Boosting", "Neural"]:
                row[key + "_mae"] = abs(d.actual - d[key]).mean()
                row[key + "_coverage"] = d[key + "_covered"].mean()
            row["gap_low"], row["gap_high"] = country_interval(d)
            results.append(row)
    return pd.DataFrame(results)


def main():
    from .learn import read

    rows = validate(read())
    summary = summarize(rows)
    decomposition().to_csv(OUT / "model_swaps.csv", index=False)
    print(summary.to_string(index=False))
    rows.to_csv(OUT / "transfer_predictions.csv", index=False)
    summary.to_csv(OUT / "transfer.csv", index=False)


if __name__ == "__main__":
    main()
