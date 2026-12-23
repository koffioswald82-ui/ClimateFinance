from pathlib import Path

import numpy as np
import pandas as pd

from .engine import Limits, optimize, report, simulate


def evaluate():
    out = Path("results")
    d = pd.read_csv(out / "projects.csv")
    weights = pd.read_csv(out / "weights.csv", index_col="ID")
    assert np.array_equal(d.ID, weights.index)
    lim = Limits()
    draws = np.load(out / "Boosting.npy")
    test = simulate(d, "Boosting", draws, "Orderly", 8192, 101)
    rows = []
    design = simulate(d, "Boosting", draws, "Orderly", 384, 10)
    policy = []
    for share in [0, 0.1, 0.2, 0.3, 0.4]:
        x = optimize(d, design, Limits(low_income=share), [[1] * 4])[0]
        policy.append(
            dict(
                floor=share,
                realized=x[d.income == "Low income"].sum(),
                reallocated=abs(x - weights.Balanced).sum() / 2,
                **report(test, x, lim),
            )
        )
    pd.DataFrame(policy).to_csv(out / "policy.csv", index=False)
    for n in (192, 384, 1536):
        for seed in range(10, 20):
            sim = simulate(d, "Boosting", draws, "Orderly", n, seed)
            for name, w in zip(
                ["Tail", "Balanced"],
                optimize(d, sim, lim, [[0, 1, 0, 0], [1, 1, 1, 1]]),
            ):
                rows.append(
                    dict(
                        n=n,
                        seed=seed,
                        portfolio=name,
                        fit=report(sim, w, lim)["CVaR"],
                        turnover=abs(w - weights[name]).sum() / 2,
                        **report(test, w, lim),
                    )
                )
    pd.DataFrame(rows).to_csv(out / "stability.csv", index=False)
    rows = []
    for model in ["Boosting", "Neural", "actual"]:
        sim = simulate(
            d,
            model,
            np.zeros((1, 2)) if model == "actual" else np.load(out / f"{model}.npy"),
            "Orderly",
            8192,
            101,
        )
        for name in ["Balanced", "Neural balanced", "Tail", "Return"]:
            rows.append(
                dict(
                    model=model,
                    portfolio=name,
                    **report(sim, weights[name].values, lim),
                )
            )
    pd.DataFrame(rows).to_csv(out / "sensitivity.csv", index=False)


if __name__ == "__main__":
    evaluate()
