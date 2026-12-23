from pathlib import Path

import numpy as np
import pandas as pd

from .engine import (
    PATHS,
    Limits,
    minimum_variance,
    nondominated,
    optimize,
    posterior,
    report,
    simulate,
    universe,
)

OUT = Path("results")


def run():
    df = pd.read_csv(OUT / "estimates.csv")
    d = universe(df)
    d.to_csv(OUT / "projects.csv", index=False)
    lim = Limits()
    prefs = np.vstack(
        [np.ones(4) / 4, np.eye(4), np.random.default_rng(16).dirichlet(np.ones(4), 32)]
    )
    names = ["Balanced", "Return", "Tail", "Carbon", "Social"] + [
        f"P{i:02}" for i in range(32)
    ]
    for method in ["Boosting", "Neural"]:
        draws = posterior(df, method)
        np.save(OUT / f"{method}.npy", draws)
        sim = simulate(d, method, draws, "Orderly", 384, 10)
        if method == "Boosting":
            w = optimize(d, sim, lim, prefs)
            w = np.vstack([w, minimum_variance(d, sim, lim)])
            rows = pd.DataFrame(
                [report(sim, x, lim) for x in w], index=names + ["Min variance"]
            )
            rows.to_csv(OUT / "design.csv")
        else:
            w = np.vstack([w, optimize(d, sim, lim, prefs[:1])])
    names += ["Min variance", "Neural balanced"]
    pd.DataFrame(w.T, index=d.ID, columns=names).to_csv(OUT / "weights.csv")
    result = []
    for path in PATHS:
        sim = simulate(d, "Boosting", np.load(OUT / "Boosting.npy"), path, 8192, 101)
        rows = pd.DataFrame([report(sim, x, lim) for x in w])
        rows["efficient"] = rows.index.isin(nondominated(rows))
        rows["path"] = path
        rows["portfolio"] = names
        result.append(rows)
        np.savez_compressed(
            OUT / f"{path}.npz",
            returns=sim[0].astype("float32"),
            tonnes=sim[1],
            social=sim[2],
            price=sim[3],
        )
    pd.concat(result).to_csv(OUT / "evaluation.csv", index=False)
    for method in ("Boosting", "Neural"):
        # An alternative common evaluation replaces simulated cost by the recorded amount per MW.
        alt = d.copy()
        alt[method] = alt.actual
        sim = simulate(alt, method, np.zeros((1, 2)), "Orderly", 8192, 101)
        print(method, report(sim, w[0 if method == "Boosting" else -1], lim))


if __name__ == "__main__":
    run()
