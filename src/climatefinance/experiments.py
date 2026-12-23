"""Reproduce the published benchmark and run a strictly earlier validation grid."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results")
GRID = list(product([0.002, 0.006, 0.012], [0.0, 0.12], range(3)))


def split(d):
    return (d.year <= 2020).to_numpy().copy(), (d.year == 2021).to_numpy().copy()


def grid_search(d, configs=GRID):
    import torch

    from .learn import encode, fit_network

    torch.set_num_threads(1)
    d = d[d.year <= 2021].reset_index(drop=True)
    fit, valid = split(d)
    if not fit.any() or not valid.any():
        raise ValueError(
            "Both pre-2021 data and the 2021 validation cohort are required"
        )
    encoded = encode(d, fit)
    history = []
    for lr, dropout, seed in configs:
        config = {
            "lr": lr,
            "dropout": dropout,
            "seed": seed,
            "n_fit": int(fit.sum()),
            "n_validation": int(valid.sum()),
        }

        def log(row, config=config):
            history.append(config | row)

        fit_network(encoded, fit, valid, seed, lr=lr, dropout=dropout, log=log)
    return pd.DataFrame(history)


def ranking(history):
    final = history.loc[history.epoch == 65]
    return (
        final.groupby(["lr", "dropout"], as_index=False)
        .agg(
            mean_loss=("validation_pinball", "mean"),
            sd_loss=("validation_pinball", "std"),
            mae=("validation_mae", "mean"),
            seeds=("seed", "nunique"),
        )
        .sort_values("mean_loss")
    )


def benchmark():
    from tempfile import TemporaryDirectory

    from .learn import read, train

    d = read()
    history = []
    with TemporaryDirectory() as temp:
        dest = Path(temp)
        train(
            d.copy(),
            dest,
            callback=lambda seed: lambda row: history.append({"seed": seed} | row),
        )
        actual = pd.read_csv(dest / "metrics.csv").set_index("model")
        expected = pd.read_csv(OUT / "metrics.csv").set_index("model")
        np.testing.assert_allclose(actual.loc[expected.index], expected, atol=1e-5)
    pd.DataFrame(history).to_csv(OUT / "training.csv", index=False)
    grid = grid_search(d)
    grid.to_csv(OUT / "validation.csv", index=False)
    print(ranking(grid).to_string(index=False))


if __name__ == "__main__":
    benchmark()
