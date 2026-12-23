"""Publish an interactive W&B report for a populated ClimateFinance project."""

from .experiments import ranking
from .wb import ENTITY, MODE, PROJECT, load


def build(entity, project):
    import wandb_workspaces.reports.v2 as wr

    def grid(*panels):
        return wr.PanelGrid(
            runsets=[wr.Runset(entity=entity, project=project, name="ClimateFinance")],
            panels=list(panels),
        )

    def line(title, x, *metrics):
        return wr.LinePlot(title=title, x=x, y=list(metrics))

    best = ranking(load("validation")).iloc[0]
    metrics = load("metrics").set_index("model")
    policy = load("policy").set_index("floor")
    robustness = (
        load("stability")
        .query("portfolio=='Tail'")
        .groupby("n")[["fit", "CVaR"]]
        .mean()
    )
    base = load("evaluation").query("portfolio=='Balanced'").set_index("path")
    report = wr.Report(
        entity=entity,
        project=project,
        title="Who receives the green dollar?",
        description="Oswald Jaures KOFFI · Forecasting investment commitments and allocating a simulated $100 million across renewable infrastructure.",
    )
    report.blocks = [
        wr.MarkdownBlock(
            "Across 151 projects in 38 economies, the balanced allocation sends no money to the six projects in low-income economies. What would it take to change that result?"
        ),
        wr.H1("A spending floor changes the portfolio"),
        wr.MarkdownBlock(
            f"At a 20% minimum, {policy.loc[0.2, 'reallocated']:.1%} of capital changes projects. The modeled return moves from {policy.loc[0, 'mean']:.2%} to {policy.loc[0.2, 'mean']:.2%}. The horizontal axis is the required fraction of the fund. Both financial series are fractions of capital."
        ),
        grid(
            line(
                "Mean return and expected shortfall",
                "low_income_floor",
                "mean_return",
                "tail_loss",
            ),
            line("Share of the fund reallocated", "low_income_floor", "reallocated"),
        ),
        wr.H1("Which commitment forecast held up?"),
        wr.MarkdownBlock(
            f"We train through 2021, calibrate intervals on 88 projects in 2022 and test on 255 records from 2023–24. Boosted trees achieve an absolute error of {metrics.loc['Boosting', 'mae']:.3f} million USD per MW. The neural ensemble reaches {metrics.loc['Neural', 'mae']:.3f}. Both intervals fall short of the 80% target. See the country and technology tables in each test run."
        ),
        grid(
            wr.BarPlot(
                title="Mean absolute error · USD million per MW", metrics=["test_mae"]
            ),
            wr.BarPlot(
                title="Adjusted coverage · target 0.80", metrics=["test_coverage"]
            ),
        ),
        wr.H1("Inspect the neural ensemble"),
        wr.MarkdownBlock(
            "Each line tracks one of three initializations. Both losses use log commitment per MW at quantiles 0.1, 0.5 and 0.9. The 2022 cohort calibrates uncertainty and does not determine the stopping epoch."
        ),
        grid(
            line("Training loss", "epoch", "training_loss"),
            line("2022 calibration loss", "epoch", "calibration_loss"),
        ),
        wr.H1("An earlier test of the training recipe"),
        wr.MarkdownBlock(
            f"A separate grid fits 1,809 projects through 2020 and validates on 73 projects in 2021. Each curve averages three seeds. At epoch 65 the lowest mean pinball loss is {best.mean_loss:.4f} with learning rate {best.lr:g} and dropout {best.dropout:.0%}. The published portfolio retains the original training recipe. This comparison does not establish a gain on future cohorts."
        ),
        grid(
            line("2021 validation loss", "epoch", "grid_loss"),
            line("Standard deviation across seeds", "epoch", "grid_sd"),
        ),
        wr.H1("Did Bayesian search improve the result?"),
        wr.MarkdownBlock(
            f"Six trials use the same split and three seeds per trial. The best validation loss is {load('bayesian').mean_loss.min():.4f}, compared with {best.mean_loss:.4f} on the fixed grid. Six proposals give little evidence about how the methods compare at larger search budgets."
        ),
        grid(
            line("Bayesian search · validation loss", "epoch", "sweep_loss"),
            line("Mean absolute error · USD million per MW", "epoch", "sweep_mae"),
        ),
        wr.H1("How much risk does the optimizer miss?"),
        wr.MarkdownBlock(
            f"Across ten design seeds, estimated 95% CVaR averages {robustness.loc[384, 'fit']:.2%} at 384 design draws and {robustness.loc[384, 'CVaR']:.2%} on a fresh panel of 8,192 draws. Every design uses the same evaluation panel. The balanced portfolio has {base.loc['Orderly', 'CVaR']:.2%} expected shortfall in the orderly scenario and {base.loc['High warming', 'CVaR']:.2%} under high warming."
        ),
        grid(
            line(
                "Minimum-CVaR portfolios · ten seeds per sample size",
                "draws",
                "design_cvar",
                "evaluation_cvar",
            )
        ),
        wr.H1("Sources and limitations"),
        wr.MarkdownBlock(
            "The [World Bank PPI database](https://ppi.worldbank.org/en/ppidata) supplies investment commitments and planned capacity. Returns, carbon prices, avoided emissions and social scores are assumptions or model outputs. The historical data do not establish realized performance. [Paper](https://github.com/koffioswald82-ui/ClimateFinance/blob/main/paper/main.pdf) · [Code and experiment tables](https://github.com/koffioswald82-ui/ClimateFinance)"
        ),
    ]
    return report


if __name__ == "__main__":
    if not ENTITY or MODE != "online":
        raise SystemExit("Set WANDB_ENTITY and WANDB_MODE=online to publish.")
    report = build(ENTITY, PROJECT)
    report.save()
    print(report.url)
