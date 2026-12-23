"""Log only the explicitly selected ClimateFinance research outputs."""

import argparse
import os
from pathlib import Path

import pandas as pd

import wandb

from .experiments import OUT, ranking

PROJECT = os.getenv("WANDB_PROJECT", "ClimateFinance")
ENTITY = os.getenv("WANDB_ENTITY")
MODE = os.getenv("WANDB_MODE", "offline")
SETTINGS = wandb.Settings(
    disable_git=True,
    disable_code=True,
    save_code=False,
    console="off",
    x_disable_meta=True,
    x_disable_machine_info=True,
    x_disable_stats=True,
    host="climatefinance",
)


def start(name, kind, config):
    if MODE not in ("online", "offline", "disabled"):
        raise ValueError("Choose offline, online or disabled")
    if MODE == "online" and not ENTITY:
        raise ValueError("Specify WANDB_ENTITY for online uploads")
    return wandb.init(
        entity=ENTITY,
        project=PROJECT,
        mode=MODE,
        job_type=kind,
        name=name,
        config=config,
        settings=SETTINGS,
    )


def load(name):
    return pd.read_csv(OUT / f"{name}.csv")


def curves():
    for seed, frame in load("training").groupby("seed"):
        with start(
            f"Neural · seed {seed}",
            "calibration",
            {
                "seed": int(seed),
                "epochs": 65,
                "lr": 0.006,
                "dropout": 0.12,
                "train_end": 2021,
                "calibration": 2022,
            },
        ) as run:
            for row in frame.to_dict("records"):
                run.log(
                    {
                        "epoch": row["epoch"],
                        "training_loss": row["train_pinball"],
                        "calibration_loss": row["validation_pinball"],
                        "calibration_mae": row["validation_mae"],
                    }
                )
    grid = load("validation")
    for (lr, drop), frame in grid.groupby(["lr", "dropout"]):
        with start(
            f"LR {lr} · dropout {drop}",
            "validation",
            {
                "lr": lr,
                "dropout": drop,
                "train_end": 2020,
                "validation": 2021,
                "seeds": [0, 1, 2],
                "epochs": 65,
            },
        ) as run:
            for epoch, g in frame.groupby("epoch"):
                run.log(
                    {
                        "epoch": int(epoch),
                        "grid_loss": g.validation_pinball.mean(),
                        "grid_sd": g.validation_pinball.std(),
                        "grid_mae": g.validation_mae.mean(),
                        **{
                            f"loss_seed_{r.seed}": r.validation_pinball
                            for r in g.itertuples()
                        },
                    }
                )
            run.log({"seed_history": wandb.Table(dataframe=frame)})


def benchmarks():
    d = load("estimates").query("year>=2023")
    for row in load("metrics").to_dict("records"):
        name = row.pop("model")
        with start(
            name,
            "test",
            {
                "model": name,
                "train_end": 2021,
                "calibration": 2022,
                "test": "2023-24",
                "projects": len(d),
            },
        ) as run:
            errors = d.assign(error=(d.actual - d[name]).abs())
            run.log({f"test_{key}": v for key, v in row.items()})
            for group in ["tech", "country"]:
                summary = (
                    errors.groupby(group).error.agg(["size", "mean"]).reset_index()
                )
                run.log({f"mae_by_{group}": wandb.Table(dataframe=summary)})
            if name == "Neural":
                art = wandb.Artifact("quantile-ensemble", type="model")
                for seed in range(3):
                    art.add_file(str(OUT / f"net{seed}.pt"))
                run.log_artifact(art)


def portfolio():
    with start(
        "Allocation study",
        "allocation",
        {
            "usd_m": 100,
            "confidence": 0.95,
            "design": 384,
            "evaluation": 8192,
            "design_seed": 10,
            "evaluation_seed": 101,
        },
    ) as run:
        for path, frame in load("evaluation").groupby("path"):
            balanced = frame[frame.portfolio == "Balanced"].iloc[0]
            key = path.lower().replace(" ", "_")
            run.summary[f"{key}_cvar"] = float(balanced.CVaR)
            run.summary[f"{key}_return"] = float(balanced["mean"])
            run.log(
                {
                    f"{key}_frontier": wandb.plot.scatter(
                        wandb.Table(dataframe=frame),
                        "CVaR",
                        "mean",
                        title=f"{path} · 39 portfolio designs",
                    )
                }
            )
        for row in load("policy").to_dict("records"):
            run.log(
                {
                    "low_income_floor": row["floor"],
                    "mean_return": row["mean"],
                    "tail_loss": row["CVaR"],
                    "reallocated": row["reallocated"],
                    "avoided_tonnes": row["tonnes"],
                }
            )
        for n, g in load("stability").query("portfolio=='Tail'").groupby("n"):
            run.log(
                {
                    "draws": int(n),
                    "design_cvar": g.fit.mean(),
                    "evaluation_cvar": g.CVaR.mean(),
                }
            )
        run.log(
            {
                "validation_grid": wandb.Table(dataframe=ranking(load("validation"))),
                "model_sensitivity": wandb.Table(dataframe=load("sensitivity")),
            }
        )
        art = wandb.Artifact("research-tables", type="evaluation")
        for table in [
            "metrics",
            "validation",
            "training",
            "policy",
            "evaluation",
            "stability",
            "sensitivity",
        ]:
            art.add_file(str(OUT / f"{table}.csv"))
        art.add_file(str(Path("data/checksums")))
        run.log_artifact(art)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=["all", "curves", "benchmarks", "portfolio"],
        default="all",
        nargs="?",
    )
    stage = parser.parse_args().stage
    for func in [curves, benchmarks, portfolio]:
        if stage in ("all", func.__name__):
            func()
