"""Run from the project root with streamlit run app.py."""

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from climatefinance.engine import PATHS, TECH, Limits, optimize, report, simulate

st.set_page_config(page_title="ClimateFinance", layout="wide")


@st.cache_data
def inputs():
    d = pd.read_csv("results/projects.csv")
    world = gpd.read_file("data/world.geojson")[["ISO_A3_EH", "geometry"]]
    return d, world


@st.cache_data
def solve(limits, priority, method, design):
    draws = np.load(f"results/{method}.npy")
    sample = simulate(d, method, draws, design, 384, 10)
    w = optimize(d, sample, limits, [priority])[0]
    rows = []
    for path in PATHS:
        sim = simulate(d, method, draws, path, 8192, 101)
        rows.append(dict(path=path, **report(sim, w, limits)))
    return w, pd.DataFrame(rows).set_index("path")


view = st.sidebar.radio(
    "ClimateFinance", ["Portfolio", "Experiments", "Film", "Interactive globe", "Paper"]
)
if view != "Portfolio":
    st.title(view)
    st.caption("ClimateFinance  ·  Oswald Jaures KOFFI")
    if view == "Experiments":
        from climatefinance.experiments import ranking

        st.link_button(
            "Open W&B report",
            "https://forge.coreweave.com/wandb/koffioswald82-skema-business-school/ClimateFinance/reports/Who-receives-the-green-dollar--VmlldzoxODQ3MDQxNw==",
        )
        st.subheader("Which settings held up in 2021?")
        st.caption(
            "1,809 training projects through 2020 · 73 validation projects · 3 seeds per setting"
        )
        grid = pd.read_csv("results/validation.csv")
        panel = grid.groupby(
            ["lr", "dropout", "epoch"], as_index=False
        ).validation_pinball.mean()
        panel["Setting"] = panel.apply(
            lambda r: f"LR {r.lr:g} · dropout {r.dropout:.0%}", axis=1
        )
        st.plotly_chart(
            px.line(
                panel,
                x="epoch",
                y="validation_pinball",
                color="Setting",
                labels={"epoch": "Epoch", "validation_pinball": "Mean pinball loss"},
            )
        )
        st.dataframe(ranking(grid), hide_index=True)
        st.caption(
            "Lower loss is better. Each row summarizes epoch 65. MAE is in USD million per MW."
        )
        st.subheader("Bayesian search")
        st.dataframe(pd.read_csv("results/bayesian.csv"), hide_index=True)
        st.subheader("Final evaluation · 2023–24")
        st.write(
            "The original models were trained through 2021. The earlier validation experiments did not change these models or the portfolio."
        )
        st.dataframe(pd.read_csv("results/metrics.csv"), hide_index=True)
        st.download_button(
            "Download all validation curves",
            Path("results/validation.csv").read_bytes(),
            "validation.csv",
        )
    elif view == "Film":
        film = Path("demo/ClimateFinance.mp4")
        with st.container(width=580):
            st.video(str(film))
        st.download_button("Download MP4", film.read_bytes(), film.name, "video/mp4")
    elif view == "Interactive globe":
        import streamlit.components.v1 as components

        page = Path("demo/ClimateFinance.html")
        components.html(page.read_text(), height=640)
        st.download_button(
            "Download offline presentation", page.read_bytes(), page.name, "text/html"
        )
    else:
        article = Path("paper/main.pdf")
        st.subheader("Who receives the green dollar?")
        st.download_button(
            "Open or save the 11-page paper",
            article.read_bytes(),
            "ClimateFinance.pdf",
            "application/pdf",
        )
        st.markdown(
            "**Data**  ·  [World Bank PPI](https://ppi.worldbank.org/en/ppidata)  ·  [Our World in Data](https://github.com/owid/co2-data)"
        )
        st.image("demo/preview.jpg")
    st.stop()

d, world = inputs()
with st.sidebar:
    st.header("Investment mandate")
    method = st.selectbox("Commitment model", ["Boosting", "Neural"])
    design = st.selectbox("Design scenario", list(PATHS))
    budget = st.number_input("Capital · USD millions", 1, 5000, 100)
    caps = [
        st.slider(label + " cap (%)", 1, 100, x) / 100
        for label, x in zip(["Project", "Country", "Technology"], [8, 22, 55])
    ]
    floor = st.slider("Minimum modeled return (%)", -5.0, 20.0, 2.5, 0.5)
    alpha = st.selectbox("Tail confidence", [0.95, 0.90, 0.99])
    minimum = st.slider("Low-income economies · minimum (%)", 0, 50, 0)
    lim = Limits(budget, *caps, floor / 100, alpha, minimum / 100)
    st.subheader("Relative priorities")
    priority = tuple(
        st.slider(k, 0, 10, 5)
        for k in ["Return", "Lower CVaR", "Avoided CO₂", "Social score"]
    )
st.title("ClimateFinance")
st.caption("Oswald Jaures KOFFI  ·  Portfolio laboratory")
st.caption("2024 renewable infrastructure  /  151 projects  /  38 economies")
st.write(
    "PPI records financing commitments. Returns, avoided emissions and social scores below are one-year simulations. The three stress tests use illustrative assumptions."
)
try:
    w, metrics = solve(lim, priority, method, design)
except ValueError as exc:
    st.error(str(exc))
    st.stop()
m = metrics.loc[design]
for col, (key, label, fmt) in zip(
    st.columns(5),
    [
        ("mean", "Expected return", ".2%"),
        ("VaR", "VaR · loss", ".2%"),
        ("CVaR", "CVaR · loss", ".2%"),
        ("tonnes", "Avoided tCO₂", ",.0f"),
        ("social", "Social points", ",.1f"),
    ],
):
    col.metric(label, format(m[key], fmt))
portfolio, stress, frontier, models = st.tabs(
    ["Holdings", "Climate stress", "Pareto analysis", "Model evidence"]
)
with portfolio:
    holdings = (
        d.assign(weight=w, allocation_m=w * budget)
        .query("weight>1e-7")
        .sort_values("weight", ascending=False)
    )
    st.caption(
        f"{len(holdings)} holdings across {holdings.country.nunique()} economies · {w[d.income == 'Low income'].sum():.1%} in low-income economies"
    )
    left, right = st.columns([2, 1])
    geo = world.join(holdings.groupby("iso_code").weight.sum() * 100, on="ISO_A3_EH")
    fig, ax = plt.subplots(figsize=(10, 4))
    geo[geo.ISO_A3_EH != "ATA"].plot(
        column="weight",
        legend=True,
        cmap="YlGnBu",
        missing_kwds={"color": "#e6ebed"},
        ax=ax,
        legend_kwds={"label": "Capital (%)", "shrink": 0.65},
    )
    ax.axis("off")
    left.pyplot(fig)
    plt.close(fig)
    right.plotly_chart(
        px.bar(
            holdings.groupby("tech", as_index=False).allocation_m.sum(),
            x="tech",
            y="allocation_m",
            labels={"tech": "", "allocation_m": "USD million"},
            color_discrete_sequence=["#08766e"],
        )
    )
    st.dataframe(
        holdings[
            [
                "name",
                "country",
                "tech",
                "mw",
                "usd_m",
                "allocation_m",
                "weight",
                "co2_per_capita",
            ]
        ],
        hide_index=True,
    )
    st.caption(
        "usd_m is the recorded commitment. co2_per_capita is national CO₂ in tonnes per person in 2022 (OWID), shown for context only."
    )
    st.download_button(
        "Download holdings", holdings.to_csv(index=False), "holdings.csv"
    )
with stress:
    st.subheader("Same investments under each transition")
    st.dataframe(
        metrics.style.format(
            {
                "mean": "{:.2%}",
                "VaR": "{:.2%}",
                "CVaR": "{:.2%}",
                "tonnes": "{:,.0f}",
                "social": "{:,.1f}",
            }
        )
    )
    path = st.radio("Inspect draws", list(PATHS), horizontal=True)
    sim = simulate(d, method, np.load(f"results/{method}.npy"), path, 8192, 101)
    left, right = st.columns(2)
    left.plotly_chart(
        px.histogram(x=sim[0] @ w * 100, labels={"x": "Portfolio return (%)"}, nbins=85)
    )
    right.plotly_chart(
        px.histogram(x=sim[3], labels={"x": "Carbon price (USD/t)"}, nbins=85)
    )
    st.dataframe(
        pd.DataFrame(
            PATHS,
            index=[
                "Anchor USD/t",
                "Log volatility",
                "Event probability",
                "Policy jump probability",
            ],
        ).T
    )
    st.caption(
        "Each draw shares a global price and a market shock. Country events reduce generation. Only 15% of modeled carbon value reaches cash flow."
    )
with frontier:
    st.subheader("Published experiment · fixed $100m mandate")
    st.write(
        "These 39 reference portfolios use the paper’s default caps and 95% CVaR. Sidebar changes affect the other tabs’ live portfolio only."
    )
    path = st.selectbox("Evaluation scenario", list(PATHS))
    f = pd.read_csv("results/evaluation.csv").query("path==@path")
    st.plotly_chart(
        px.scatter(
            f,
            x="CVaR",
            y="mean",
            size="tonnes",
            color="social",
            symbol="efficient",
            hover_name="portfolio",
            labels={"mean": "Expected return", "efficient": "Nondominated"},
        )
        .update_xaxes(tickformat=".1%")
        .update_yaxes(tickformat=".1%")
    )
    st.dataframe(f, hide_index=True)
with models:
    st.write(
        "2023–24 holdout · commitment intensity in current USD million per MW. Pinball loss uses log intensity. Target interval coverage is 80%."
    )
    st.dataframe(pd.read_csv("results/metrics.csv"), hide_index=True)
    st.dataframe(
        pd.DataFrame(
            TECH,
            index=[
                "Capacity factor",
                "Net USD/MWh",
                "tCO₂/MWh",
                "Event loss",
                "Social units/MW",
            ],
        ).T
    )
    st.caption(
        "Assumed engineering inputs. Social units are multiplied by 2, 1.5 or 1 for low, lower-middle and upper-middle income economies."
    )
    st.download_button(
        "Export model sensitivity",
        Path("results/sensitivity.csv").read_bytes(),
        "sensitivity.csv",
    )
