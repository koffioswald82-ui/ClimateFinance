import pandas as pd
import pytest

from climatefinance.experiments import OUT, ranking, split


def test_temporal_separation():
    fit, valid = split(pd.DataFrame({"year": [2019, 2020, 2021, 2022, 2023, 2024]}))
    assert fit.tolist() == [True, True, False, False, False, False]
    assert valid.tolist() == [False, False, True, False, False, False]


def test_recorded_curves():
    grid = pd.read_csv(OUT / "validation.csv")
    assert len(grid) == 6 * 3 * 65
    assert not grid.duplicated(["lr", "dropout", "seed", "epoch"]).any()
    assert grid.epoch.between(1, 65).all()
    scores = ranking(grid)
    assert len(scores) == 6 and scores.seeds.eq(3).all()
    assert scores.iloc[0].mean_loss == pytest.approx(0.127793, abs=1e-6)
    train = pd.read_csv(OUT / "training.csv")
    assert train.groupby("seed").epoch.nunique().tolist() == [65, 65, 65]


def test_report_without_network():
    pytest.importorskip("wandb_workspaces")
    from climatefinance.wb_report import build

    report = build("example", "ClimateFinance")
    assert len(report.blocks) >= 18 and report.project == "ClimateFinance"


def test_online_requires_entity(monkeypatch):
    pytest.importorskip("wandb")
    from climatefinance import wb

    monkeypatch.setattr(wb, "MODE", "online")
    monkeypatch.setattr(wb, "ENTITY", None)
    with pytest.raises(ValueError, match="WANDB_ENTITY"):
        wb.start("test", "test", {})
