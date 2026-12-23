"""Estimate commitment intensity before observing the financing amount."""

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingRegressor
from torch import nn

TECH = {
    "Solar PV": "Solar",
    "Wind, onshore": "Wind",
    "Small Hydro (<50MW)": "Hydro",
    "Biomass": "Biomass",
}
Q = np.array([0.1, 0.5, 0.9])


def read():
    d = pd.read_stata("data/ppi.dta")
    d = d[
        (d.capacity == "MW")
        & d.technol.isin(TECH)
        & (d.investment > 0)
        & (d.pcapacity > 0)
        & (d.IY == d.FCY)
    ].copy()
    # Ambiguous multi-row projects cannot be counted twice.
    d = d[~d.ID.duplicated(keep=False)].sort_values(["IY", "ID"]).reset_index(drop=True)
    d = d[
        [
            "ID",
            "IY",
            "country",
            "Region",
            "income",
            "name",
            "technol",
            "pcapacity",
            "investment",
        ]
    ].rename(columns={"IY": "year", "pcapacity": "mw", "investment": "usd_m"})
    d["tech"] = d.pop("technol").map(TECH)
    d["actual"] = d.usd_m / d.mw
    return d


class QuantileNet(nn.Module):
    def __init__(self, sizes, dropout=0.12):
        super().__init__()
        self.emb = nn.ModuleList(nn.Embedding(n + 1, 5, padding_idx=0) for n in sizes)
        self.head = nn.Sequential(
            nn.Linear(2 + 5 * len(sizes), 64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 3),
        )

    def forward(self, x, c):
        h = self.head(
            torch.cat([x] + [layer(col) for layer, col in zip(self.emb, c.T)], 1)
        )
        a, b, z = h.unbind(1)
        return torch.stack(
            [b - nn.functional.softplus(a), b, b + nn.functional.softplus(z)], 1
        )


def encode(d, fit):
    """Fit numeric scaling and category vocabularies on past projects only."""
    y = np.log(d.actual.to_numpy())
    x = np.column_stack([d.year, np.log(d.mw)])
    avg = x[fit].mean(0)
    sd = x[fit].std(0)
    x = torch.FloatTensor((x - avg) / sd)
    cats = ["country", "Region", "income", "tech"]
    vocab = {
        k: {v: i + 1 for i, v in enumerate(d.loc[fit, k].astype(str).unique())}
        for k in cats
    }
    c = torch.LongTensor(
        np.array([[vocab[k].get(v, 0) for v in d[k].astype(str)] for k in cats]).T
    )
    return x, c, y, avg, sd, vocab


def fit_network(
    encoded, fit, validation, seed, lr=0.006, dropout=0.12, epochs=65, log=None
):
    x, c, y, _avg, _sd, vocab = encoded
    target = torch.FloatTensor(y[fit, None])
    torch.manual_seed(seed)
    model = QuantileNet(list(map(len, vocab.values())), dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    q = torch.FloatTensor(Q)

    def pinball(err):
        return torch.maximum(err * q, err * torch.FloatTensor(Q - 1)).mean()

    xt, ct = x[fit], c[fit]
    for epoch in range(1, epochs + 1):
        model.train()
        for ix in torch.randperm(len(target)).split(128):
            loss = pinball(target[ix] - model(xt[ix], ct[ix]))
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        if log is not None:
            with torch.no_grad():
                pred = model(x[validation], c[validation])
                err = torch.FloatTensor(y[validation, None]) - pred
                log(
                    {
                        "epoch": epoch,
                        "train_pinball": float(pinball(target - model(xt, ct))),
                        "validation_pinball": float(pinball(err)),
                        "validation_mae": float(
                            np.abs(
                                np.exp(y[validation]) - np.exp(pred.numpy()[:, 1])
                            ).mean()
                        ),
                    }
                )
    return model


def forecast(d, fit, cal, out=None, callback=None):
    """Use the same frozen training recipe for every validation fold."""
    torch.set_num_threads(1)
    encoded = encode(d, fit)
    x, c, y, avg, sd, vocab = encoded
    predictions = []
    for seed in range(3):
        model = fit_network(
            encoded, fit, cal, seed, log=None if callback is None else callback(seed)
        )
        if out is not None:
            torch.save(
                {
                    "state": model.state_dict(),
                    "vocab": vocab,
                    "mean": avg.tolist(),
                    "sd": sd.tolist(),
                },
                out / f"net{seed}.pt",
            )
        predictions.append(model(x, c).detach().numpy())
    features = np.column_stack(
        [x.numpy()]
        + [np.eye(len(v) + 1)[col] for v, col in zip(vocab.values(), c.numpy().T)]
    )
    tree = np.stack(
        [
            GradientBoostingRegressor(
                loss="quantile",
                alpha=q,
                n_estimators=120,
                min_samples_leaf=12,
                random_state=42,
            )
            .fit(features[fit], y[fit])
            .predict(features)
            for q in Q
        ],
        1,
    )
    return {
        "Constant": np.tile(np.quantile(y[fit], Q), (len(y), 1)),
        "Boosting": np.sort(tree, axis=1),
        "Neural": np.mean(predictions, axis=0),
    }


def correction(p, y, cal):
    scores = np.maximum(p[cal, 0] - y[cal], y[cal] - p[cal, 2])
    return max(0, np.sort(scores)[int(np.ceil(0.8 * (len(scores) + 1))) - 1])


def train(d, out, callback=None):
    fit = (d.year <= 2021).to_numpy().copy()
    cal = (d.year == 2022).to_numpy().copy()
    test = (d.year >= 2023).to_numpy()
    y = np.log(d.actual.to_numpy())
    rows = []
    for name, p in forecast(d, fit, cal, out, callback).items():
        delta = correction(p, y, cal)
        lo, mid, hi = p.T
        err = y[test, None] - p[test]
        rows.append(
            {
                "model": name,
                "mae": abs(np.exp(mid[test]) - d.actual[test]).mean(),
                "pinball": np.maximum(Q * err, (Q - 1) * err).mean(),
                "raw": ((lo <= y) & (y <= hi))[test].mean(),
                "correction": delta,
                "coverage": ((lo - delta <= y) & (y <= hi + delta))[test].mean(),
                "width": (np.exp(hi + delta) - np.exp(lo - delta))[test].mean(),
            }
        )
        d[name] = np.exp(mid)
        if name == "Neural":
            d["lower"] = np.exp(lo - delta)
            d["upper"] = np.exp(hi + delta)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    d[test | cal].to_csv(out / "estimates.csv", index=False)
    print(fit.sum(), cal.sum(), test.sum(), pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    from pathlib import Path

    train(read(), Path("results"))
