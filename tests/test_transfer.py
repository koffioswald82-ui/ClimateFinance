from pathlib import Path

import numpy as np
import pandas as pd

from climatefinance.transfer import decomposition, folds, summarize

OUT = Path("results")


def test_folds_block_dates_and_changing_countries():
    d = pd.DataFrame(
        {
            "year": [2019, 2020, 2021, 2022, 2023, 2024] * 3,
            "country": ["A"] * 6 + ["B"] * 6 + ["C"] * 6,
            "Region": ["West"] * 6 + ["East"] * 6 + ["West"] * 4 + ["East"] * 2,
        }
    )
    for axis, label, fit, cal, test in folds(d):
        assert not ((fit & cal) | (fit & test) | (cal & test)).any()
        assert (
            d.loc[fit, "year"].max()
            < d.loc[cal, "year"].min()
            < d.loc[test, "year"].min()
        )
        if axis == "region":
            assert not set(d.loc[fit | cal, "country"]) & set(d.loc[test, "country"])
            assert label not in set(d.loc[fit | cal, "Region"])


def test_predictions_and_paired_intervals():
    d = pd.read_csv(OUT / "transfer_predictions.csv", dtype={"fold": str})
    assert not d.duplicated(["axis", "ID"]).any()
    assert d.groupby("axis").size().to_dict() == {"time": 416, "region": 255}
    assert (d.query("axis=='region'").Region == d.query("axis=='region'").fold).all()
    summary = summarize(d)
    pd.testing.assert_frame_equal(
        summary,
        pd.read_csv(OUT / "transfer.csv", dtype={"fold": str}),
        rtol=1e-6,
        atol=1e-7,
    )
    by_year = d.query("axis=='time' and year==2023").set_index("ID")
    original = pd.read_csv(OUT / "estimates.csv").set_index("ID")
    for model in ["Boosting", "Neural"]:
        np.testing.assert_allclose(
            by_year[model], original.loc[by_year.index, model], rtol=1e-5
        )


def test_common_draws():
    pd.testing.assert_frame_equal(
        decomposition(), pd.read_csv(OUT / "model_swaps.csv"), atol=1e-5
    )
