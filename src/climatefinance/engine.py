"""One-year scenarios for a hypothetical portfolio of operating assets."""

from dataclasses import dataclass

import cvxpy as cp
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import jit
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pypfopt import EfficientFrontier

# Net capacity factor, net USD/MWh, avoided tonnes/MWh, event loss, jobs proxy/MW
TECH = {
    "Solar": (0.21, 43, 0.40, 0.12, 3),
    "Wind": (0.34, 39, 0.43, 0.20, 2),
    "Hydro": (0.44, 49, 0.35, 0.32, 4),
    "Biomass": (0.68, 24, 0.12, 0.15, 6),
}
# Terminal carbon price anchor, log volatility, event probability, policy jump probability
PATHS = {
    "Orderly": (65, 0.20, 0.06, 0),
    "Delayed": (32, 0.42, 0.09, 0.18),
    "High warming": (12, 0.25, 0.19, 0),
}


@dataclass(frozen=True)
class Limits:
    budget: float = 100
    project: float = 0.08
    country: float = 0.22
    sector: float = 0.55
    floor: float = 0.025
    alpha: float = 0.95
    low_income: float = 0


def universe(df):
    d = df[df.year == 2024].copy().reset_index(drop=True)
    ow = pd.read_csv("data/owid.csv").query("year==2022").set_index("country")
    aliases = {
        "Turkiye": "Turkey",
        "Egypt, Arab Rep.": "Egypt",
        "Kyrgyz Republic": "Kyrgyzstan",
        "Côte d'Ivoire": "Cote d'Ivoire",
    }
    for field in ("iso_code", "co2_per_capita"):
        d[field] = d.country.replace(aliases).map(ow[field])
    return d


def posterior(df, method):
    """Residual model fitted only to the 2022 calibration cohort."""
    import pymc as pm

    cal = df[df.year == 2022]
    with pm.Model():
        bias = pm.Normal("bias", 0, 0.25)
        scale = pm.HalfNormal("scale", 0.5)
        pm.StudentT(
            "error",
            nu=5,
            mu=bias,
            sigma=scale,
            observed=np.log(cal.actual / cal[method]).values,
        )
        trace = pm.sample(
            800, tune=500, chains=2, cores=1, random_seed=37, progressbar=False
        )
    return np.column_stack(
        [trace.posterior[k].values.ravel() for k in ("bias", "scale")]
    )


@jit
def cash(generation, margin, abated, price, shocks):
    tonnes = generation * abated
    return (generation * margin + 0.15 * tonnes * price) / 1e6 - 0.035 + shocks, tonnes


def simulate(d, method, draws, path, n, seed):
    anchor, vol, hazard, jump = PATHS[path]
    rng = np.random.default_rng(seed)
    size = (n, len(d))
    group = pd.factorize(d.country)[0]
    shape = (n, group.max() + 1)
    cf, margin, abated, damage, jobs = np.array([TECH[t] for t in d.tech]).T
    b, s = draws[rng.integers(len(draws), size=n)].T
    cost = d[method].values * np.exp(
        np.clip(b[:, None] + s[:, None] * rng.standard_t(5, size), -1, 1)
    )
    price = (
        anchor
        * np.exp(vol * rng.normal(size=(n, 1)) - vol**2 / 2)
        * (1 + 1.5 * (rng.random((n, 1)) < jump))
    )
    events = (rng.random(shape) < hazard)[:, group]
    generation = 8760 * cf * (1 - damage * events) / cost
    shocks = (
        0.055 * rng.standard_t(5, (n, 1))
        + 0.045 * rng.normal(size=shape)[:, group]
        + 0.07 * rng.normal(size=size)
    )
    returns, tonnes = cash(jnp.array(generation), margin, abated, price, shocks)
    priority = d.income.map(
        {"Low income": 2.0, "Lower middle income": 1.5, "Upper middle income": 1.0}
    ).to_numpy()
    return (
        np.array(returns, dtype=float),
        np.asarray(tonnes).mean(0),
        priority * jobs * (1 / cost).mean(0),
        price.ravel(),
    )


def risk(r, alpha=0.95):
    if not 0 < alpha < 1:
        raise ValueError("Confidence level must be in (0,1)")
    losses = -np.asarray(r)
    v = np.quantile(losses, alpha, method="inverted_cdf")
    return v, v + np.maximum(losses - v, 0).mean() / (1 - alpha)


def report(sim, w, lim):
    r, t, j, _ = sim
    p = r @ w
    var, cvar = risk(p, lim.alpha)
    return {
        "mean": p.mean(),
        "VaR": var,
        "CVaR": cvar,
        "tonnes": t @ w * lim.budget,
        "social": j @ w * lim.budget,
    }


def bounds(d, lim):
    if lim.budget <= 0 or not 0 < lim.alpha < 1:
        raise ValueError("Invalid budget or confidence")
    cap = np.minimum(lim.project, d.usd_m.to_numpy() / lim.budget)
    groups = [
        (pd.get_dummies(d[k], dtype=float).values.T, c)
        for k, c in [("country", lim.country), ("tech", lim.sector)]
    ]
    if lim.low_income:
        groups.append(
            (
                -(d.income == "Low income").to_numpy(dtype=float)[None, :],
                -lim.low_income,
            )
        )
    return cap, groups


def optimize(d, sim, lim, preferences):
    r, t, j, _ = sim
    mu = r.mean(0)
    cap, groups = bounds(d, lim)
    w = cp.Variable(len(d), nonneg=True)
    z = cp.Variable()
    cvar = z + cp.sum(cp.pos(-r @ w - z)) / (len(r) * (1 - lim.alpha))
    constraints = [cp.sum(w) == 1, w <= cap, mu @ w >= lim.floor] + [
        g @ w <= c for g, c in groups
    ]
    pref = cp.Parameter(4, nonneg=True)
    obj = (
        pref[0] * (mu @ w) / 0.05
        - pref[1] * cvar / 0.05
        + pref[2] * (t @ w) / 1000
        + pref[3] * (j @ w) / 5
    )
    problem = cp.Problem(cp.Maximize(obj), constraints)
    weights = []
    for p in preferences:
        p = np.asarray(p, dtype=float)
        if p.shape != (4,) or min(p) < 0 or p.sum() <= 0:
            raise ValueError("Invalid preferences")
        pref.value = p / p.sum()
        problem.solve(solver="HIGHS")
        if problem.status != "optimal":
            raise ValueError(
                f"Allocation {problem.status}. Check caps and return floor."
            )
        weights.append(w.value.copy())
    return np.array(weights)


def minimum_variance(d, sim, lim):
    r = sim[0]
    cap, groups = bounds(d, lim)
    ef = EfficientFrontier(
        r.mean(0), np.cov(r.T), weight_bounds=(0, 1), solver="CLARABEL"
    )
    ef.add_constraint(lambda w: w <= cap)
    for g, c in groups:
        ef.add_constraint(lambda w, g=g, c=c: g @ w <= c)
    ef.add_constraint(lambda w: r.mean(0) @ w >= lim.floor)
    ef.min_volatility()
    return ef.weights


def nondominated(frame):
    costs = frame[["mean", "CVaR", "tonnes", "social"]].values * [-1, 1, -1, -1]
    return NonDominatedSorting().do(costs, only_non_dominated_front=True)
