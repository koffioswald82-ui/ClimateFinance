# ClimateFinance
**Oswald Jaures KOFFI** · Renewable infrastructure, cost prediction and portfolio risk

Where would a $100 million green fund invest if its mandate rewarded social impact? In this experiment the balanced portfolio sends zero dollars to low-income economies. Requiring a 20% share moves $27.9 million across projects. The difference between the target and the total reallocation reflects changes elsewhere in the portfolio.

[Interactive presentation](demo/ClimateFinance.html) · [24-second video](demo/ClimateFinance.mp4) · [Research paper](paper/main.pdf) · [LinkedIn draft](demo/LinkedIn.md)

![Three scenes from the short film](demo/preview.jpg)

## Present the experiment

[Download the repository](https://github.com/koffioswald82-ui/ClimateFinance/archive/refs/heads/main.zip) and extract it. Open **demo/ClimateFinance.html** directly in a modern browser. It contains its data and runs offline. It replays computed experiments. Drag the globe, hover over a country, press Space to pause or use the arrow keys to change chapters. Pick a point in Frontier to reveal its exposures. In Mandate switch from 0% to 20%. Restart resets the selections. The silent 24-second MP4 focuses on three charts. [Film.html](demo/Film.html) plays the same short presentation offline. On macOS after setup, double-click **Open ClimateFinance.command** for the Streamlit dashboard. The sidebar opens Portfolio, Film, Interactive globe and Paper.

For new optimizations use **make app**. Choose a commitment model and change the exposure limits or preferences. The optimizer solves a fresh linear program and evaluates the resulting holdings in three scenarios. The Pareto tab keeps the published comparison fixed. The map uses country boundaries, not project coordinates.

| Balanced design | Low-income share | One-year mean | 95% CVaR | Avoided tCO₂ |
|---|---:|---:|---:|---:|
| Original | 0% | 10.06% | 6.70% | 109,266 |
| 10% minimum | 10% | 9.91% | 6.78% | 105,220 |
| 20% minimum | 20% | 9.64% | 6.98% | 103,810 |

These are hypothetical outcomes for the orderly scenario. Positive VaR and CVaR denote losses. The model omits debt service, default recovery and currency hedging. Social points reflect assumed technology weights and income multipliers. No employment outcomes or carbon credits were verified.

## Reproduce locally

Tested with Python 3.12 on Apple Silicon. The bundled results support immediate browsing. From the project root on a fresh machine run the following commands.

```sh
make setup
make test
make app
```

The app binds to loopback. To retrain, fetch the two upstream files and verify their hashes before rebuilding.

```sh
make data
make study
make test
make track
make paper
make video
```

The lock file captures the tested environment. Other platforms may need compatible wheels. Use Tectonic on PATH or set TECTONIC to the executable path. The first paper and video builds download TeX resources and headless Chromium respectively. Tectonic runs BibTeX. The article reports the archived run, so review its numerical text after changing the data or assumptions. Rebuilding writes into results, paper and demo.

## Research design

- **learn.py** filters 11,640 World Bank records to 2,225 unique eligible projects. Fit through 2021, calibrate on 2022 and score on 2023–24. The 255 test projects include all 151 portfolio candidates. Inputs exclude financing amounts. Three PyTorch models produce ordered quantiles of log commitment per MW. Gradient boosting has the lowest aggregate test error. The 80% intervals under-cover, particularly on biomass.
- **engine.py** fits a pooled Student residual distribution in PyMC. JAX converts cost and correlated shocks into generation, avoided tonnes and returns. Each draw uses a common carbon price, country events and project noise. The TECH and PATHS constants expose the assumed inputs. Actual commitments cap ticket size. A retrospective portfolio exercise cannot establish investability.
- **study.py** solves weighted CVaR programs with CVXPY and HiGHS, compares PyPortfolioOpt minimum variance and applies pymoo nondominated sorting to 39 candidates. This samples the frontier. The principal comparison evaluates all holdings under the boosting model. The design has 384 draws and the evaluation has 8,192 new draws per path.
- **robustness.py** varies sample size, model and geographic mandate. Inspect results/stability.csv, sensitivity.csv and policy.csv. The actual row in sensitivity.csv replaces simulated cost with recorded intensity while keeping hypothetical cash flows.
- **track.py** logs parameters, source hashes, metrics and artifacts to local MLflow under mlruns by default. Set MLFLOW_TRACKING_URI only when you intend to use another store.
- **databricks/ingest.py** is an optional Databricks notebook. Copy data and results to a Unity Catalog volume, select a writable schema and a fresh snapshot name. It creates raw, clean and balanced Delta tables and checks the published cohort sizes. Cloud execution has not been tested.

## Data provenance

The repository includes processed results, Natural Earth boundaries and SHA-256 digests in data/checksums. The PPI and OWID source files are downloaded separately for retraining. Consult each provider's terms before redistributing source files.

| Input | Use |
|---|---|
| [World Bank PPI](https://ppi.worldbank.org/en/ppidata) · [Stata extract](https://www.worldbank.org/content/dam/PPI/documents/2024-PPI-Full-DTA.dta) · [Methodology](https://ppi.worldbank.org/en/methodology/ppi-methodology) | Project identifiers, investment commitments in current USD million, planned MW, technologies and country attributes |
| [Our World in Data CO₂](https://github.com/owid/co2-data) | Country codes and 2022 per capita emissions for context |
| [Natural Earth](https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_110m_admin_0_countries.geojson) | World boundaries and label coordinates for the globe |
| [NGFS](https://www.ngfs.net/ngfs-scenarios-portal/) · [Carbon Pricing Dashboard](https://carbonpricingdashboard.worldbank.org/dashboard) · [Climate Change Knowledge Portal](https://climateknowledgeportal.worldbank.org/) | Scenario framing and references for future calibration. Prices, event probabilities and damage rates are illustrative. |

The paper gives the equations, portfolio constraints, sensitivity results and bibliography. The public-facing materials are the MP4, HTML and PDF.
