import numpy as np
import pandas as pd
import pytest

from climatefinance.engine import (
    Limits,
    bounds,
    nondominated,
    optimize,
    report,
    risk,
    simulate,
)

d = pd.read_csv("results/projects.csv")
w = pd.read_csv("results/weights.csv", index_col="ID")
lim = Limits()
draws = np.load("results/Boosting.npy")


def test_risk_fractional_and_ties():
    assert risk([-1, -2, -2, -5], 0.625) == pytest.approx((2, 4))
    assert risk([0.02] * 100) == pytest.approx((-0.02, -0.02))
    with pytest.raises(ValueError):
        risk([0], 1)


def test_caps():
    assert np.array_equal(w.index, d.ID) and d.ID.is_unique and d.iso_code.notna().all()
    cap, groups = bounds(d, lim)
    assert np.allclose(w.sum(), 1) and w.min().min() >= -1e-8
    assert (w.values <= cap[:, None] + 1e-7).all()
    for g, c in groups:
        assert (g @ w.values <= c + 1e-7).all()


def test_reproduction():
    sim = simulate(d, "Boosting", draws, "Orderly", 384, 10)
    wt = optimize(d, sim, lim, [[1] * 4])[0]
    assert np.allclose(wt, w.Balanced, atol=1e-5)
    assert (sim[0].mean(0) @ w.values[:, :-1] >= lim.floor - 1e-7).all()
    with pytest.raises(ValueError):
        optimize(d, sim, Limits(country=0.01), [[1] * 4])
    with pytest.raises(ValueError):
        optimize(d, sim, lim, [[0] * 4])


def test_stress():
    values = []
    for path in ["Orderly", "High warming"]:
        sim = simulate(d, "Boosting", draws, path, 8192, 101)
        values.append(report(sim, w.Balanced.values, lim))
    assert values[0]["mean"] == pytest.approx(0.1006, abs=0.00005)
    assert values[0]["tonnes"] > values[1]["tonnes"]
    assert values[0]["CVaR"] < values[1]["CVaR"]


def test_pareto():
    frame = pd.DataFrame(
        [[1, 2, 3, 4], [2, 1, 3, 4], [0, 1, 4, 4]],
        columns=["mean", "CVaR", "tonnes", "social"],
    )
    assert set(nondominated(frame)) == {1, 2}


def test_holdout():
    x = pd.read_csv("results/estimates.csv")
    assert len(x[x.year > 2022]) == 255 and x.ID.is_unique
    assert (x.lower <= x.Neural).all() and (x.Neural <= x.upper).all()
    test = x[x.year > 2022]
    assert abs(test.actual - test.Boosting).mean() == pytest.approx(0.477297, abs=1e-6)


def test_income_floor():
    sample = simulate(d, "Boosting", draws, "Orderly", 384, 10)
    wt = optimize(d, sample, Limits(low_income=0.2), [[1] * 4])[0]
    assert wt[d.income == "Low income"].sum() >= 0.2 - 1e-8
