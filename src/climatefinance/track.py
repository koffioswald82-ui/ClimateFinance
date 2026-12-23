"""Log the finished experiment. Default to a local file store."""

import os
from pathlib import Path

import mlflow
import pandas as pd

from .engine import PATHS, TECH, Limits


def log():
    if "MLFLOW_TRACKING_URI" not in os.environ:
        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
        mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
    mlflow.set_experiment("ClimateFinance")
    with mlflow.start_run(run_name="PPI 2024 | energy allocation"):
        mlflow.log_params(
            vars(Limits())
            | {
                "train_end": 2021,
                "calibration": 2022,
                "design_seed": 10,
                "evaluation_seed": 101,
                "design_size": 384,
                "evaluation_size": 8192,
            }
        )
        mlflow.log_dict({"paths": PATHS, "technology": TECH}, "assumptions.json")
        for r in pd.read_csv("results/metrics.csv").to_dict("records"):
            name = r.pop("model")
            mlflow.log_metrics({f"{name}_{k}": v for k, v in r.items()})
        for r in (
            pd.read_csv("results/evaluation.csv")
            .query("portfolio=='Balanced'")
            .to_dict("records")
        ):
            mlflow.log_metrics(
                {
                    r["path"] + "_" + k: r[k]
                    for k in ["mean", "CVaR", "tonnes", "social"]
                }
            )
        for file in Path("results").iterdir():
            if file.suffix in [".pt", ".csv", ".npy"]:
                mlflow.log_artifact(str(file))
        mlflow.log_artifact("data/checksums")


if __name__ == "__main__":
    log()
