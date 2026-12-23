from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path("paper")
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#b3baba",
        "axes.labelcolor": "#243b4c",
        "text.color": "#243b4c",
        "pdf.fonttype": 42,
    }
)
teal, ink, rust = "#087c73", "#203d59", "#b6542a"


def save(name):
    plt.tight_layout()
    plt.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close()


df = pd.read_csv("results/estimates.csv").query("year>2022")
fig, axes = plt.subplots(1, 2, figsize=(7, 3.2), sharey=True)
for ax, k in zip(axes, ["Boosting", "Neural"]):
    for tech, c in zip(
        ["Solar", "Wind", "Hydro", "Biomass"], [teal, ink, rust, "#af8e36"]
    ):
        g = df[df.tech == tech]
        ax.scatter(g.actual, g[k], s=13, color=c, alpha=0.72, label=tech)
    ax.plot([0.1, 10], [0.1, 10], color="grey", ls="--", lw=1)
    ax.set(xscale="log", yscale="log", title=k, xlabel="Recorded commitment / MW")
axes[0].set_ylabel("Median estimate / MW")
axes[1].legend(frameon=False, fontsize=8)
save("predictions")
x = pd.read_csv("results/evaluation.csv").query("path=='Orderly'")
fig, ax = plt.subplots(figsize=(7, 3.3))
for v, marker in [(True, "o"), (False, "X")]:
    g = x[x.efficient == v]
    pts = ax.scatter(
        g.CVaR * 100,
        g["mean"] * 100,
        c=g.social,
        s=(g.tonnes / 10000) ** 2,
        marker=marker,
        cmap="viridis",
        vmin=320,
        vmax=620,
        edgecolor="white",
        lw=0.6,
    )
for k, offset in [
    ("Balanced", (5, 6)),
    ("Social", (-30, 9)),
    ("Min variance", (-70, 6)),
    ("Tail", (9, -9)),
    ("Return", (6, -3)),
]:
    a = x[x.portfolio == k].iloc[0]
    ax.annotate(
        k,
        (100 * a.CVaR, 100 * a["mean"]),
        xytext=offset,
        textcoords="offset points",
        fontsize=9,
    )
fig.colorbar(pts, label="Social points")
ax.set(xlabel="CVaR at 95% (%)", ylabel="Mean return (%)", ylim=(6.8, 11))
save("frontier")
x = pd.read_csv("results/stability.csv")
fig, axes = plt.subplots(1, 2, figsize=(7, 2.9), sharey=True)
for ax, k in zip(axes, ["Tail", "Balanced"]):
    g = x[x.portfolio == k]
    for metric, c, label in [("fit", rust, "Design"), ("CVaR", teal, "Evaluation")]:
        z = g.groupby("n")[metric].mean() * 100
        ax.plot(range(3), z, "o-", c=c, label=label)
    ax.set(xticks=range(3), xticklabels=z.index, title=k, xlabel="Design draws")
axes[0].set_ylabel("Mean CVaR (%)")
axes[1].legend(frameon=False)
save("stability")
w = pd.read_csv("results/weights.csv").Balanced.values
fig, axes = plt.subplots(1, 2, figsize=(7, 2.9))
for path, c in zip(["Orderly", "Delayed", "High warming"], [teal, rust, ink]):
    sim = np.load(f"results/{path}.npz")
    axes[0].hist(
        sim["price"], bins=np.arange(0, 151, 4), histtype="step", color=c, label=path
    )
    losses = np.sort(-sim["returns"] @ w) * 100
    axes[1].plot(np.arange(len(losses)) / len(losses) * 100, losses, c=c)
axes[0].set(xlabel="Carbon price (USD per tonne)", ylabel="Draws")
axes[0].legend(frameon=False, fontsize=8)
axes[1].set(xlim=(90, 100), ylim=(-5, 25), xlabel="Loss percentile", ylabel="Loss (%)")
save("stress")
