"""Small bounded Bayesian sweep. All trials use the 2021 cohort only."""

import wandb

from .experiments import grid_search
from .wb import ENTITY, MODE, PROJECT, SETTINGS

SPACE = {
    "name": "Cost forecasting · 2021 validation",
    "method": "bayes",
    "metric": {"name": "sweep_final_loss", "goal": "minimize"},
    "parameters": {
        "lr": {"distribution": "log_uniform_values", "min": 0.001, "max": 0.014},
        "dropout": {"distribution": "uniform", "min": 0.0, "max": 0.25},
    },
    "run_cap": 6,
}


def trial():
    from .learn import read

    with wandb.init(
        settings=SETTINGS,
        job_type="sweep",
        config={
            "train_end": 2020,
            "validation": 2021,
            "seeds": [0, 1, 2],
            "epochs": 65,
        },
    ) as run:
        cfg = run.config
        history = grid_search(
            read(), [(cfg.lr, cfg.dropout, seed) for seed in range(3)]
        )
        for epoch, frame in history.groupby("epoch"):
            run.log(
                {
                    "epoch": int(epoch),
                    "sweep_loss": frame.validation_pinball.mean(),
                    "sweep_mae": frame.validation_mae.mean(),
                }
            )
        final = history.loc[history.epoch == 65, "validation_pinball"]
        run.log({"sweep_final_loss": final.mean(), "sweep_final_sd": final.std()})


def export_sweep(sweep_id):
    import pandas as pd

    sweep = wandb.Api().sweep(f"{ENTITY}/{PROJECT}/{sweep_id}")
    rows = []
    for trial_run in sweep.runs:
        run = wandb.Api().run(f"{ENTITY}/{PROJECT}/{trial_run.id}")
        if run.state != "finished":
            raise RuntimeError(f"Incomplete trial {run.id}")
        last = {}
        for record in run.history(samples=100, pandas=False):
            last.update({k: v for k, v in record.items() if v is not None})
        rows.append(
            {
                "trial": run.id,
                "lr": run.config["lr"],
                "dropout": run.config["dropout"],
                "mean_loss": last["sweep_final_loss"],
                "sd_loss": last["sweep_final_sd"],
                "mae": last["sweep_mae"],
            }
        )
    if len(rows) != SPACE["run_cap"]:
        raise RuntimeError("Missing validation trials")
    pd.DataFrame(rows).sort_values("mean_loss").to_csv(
        "results/bayesian.csv", index=False
    )


if __name__ == "__main__":
    if MODE != "online" or not ENTITY:
        raise SystemExit("Set WANDB_ENTITY and WANDB_MODE=online for a hosted sweep.")
    sweep = wandb.sweep(SPACE, entity=ENTITY, project=PROJECT)
    wandb.agent(
        sweep, function=trial, entity=ENTITY, project=PROJECT, count=SPACE["run_cap"]
    )
    export_sweep(sweep)
