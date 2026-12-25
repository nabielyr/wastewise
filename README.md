# WasteWise

[![CI](https://github.com/nabielyr/wastewise/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nabielyr/wastewise/actions/workflows/ci.yml)
[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2E7D5B)](LICENSE)

Demand forecasting and food waste simulation for food supply chains.

Central kitchens, caterers and restaurant chains decide how much to prepare before they know how much will be ordered. Prepare too much and food is thrown away. Prepare too little and customers go unserved. WasteWise forecasts next week's orders for every meal at every distribution center, then simulates what happens when a kitchen stocks according to that forecast.

**Main result:** when both serve 95% of demand, stocking from the LightGBM forecast wastes **59.8% less food** than stocking from last week's orders, measured on ten weeks the model never saw.

![Overview page of the dashboard](reports/figures/app_overview.png)

## Questions and answers

**1. How accurately can weekly demand be forecast per center and meal?**
The error is about 28% of total orders, compared with 35% when simply repeating last week.

| Forecast | Error on test weeks (WAPE) | Average error in cross-validation (WAPE) |
|---|---:|---:|
| Last week's orders | 34.8% | 43.3% |
| Ridge regression | 27.0% | 31.1% |
| **LightGBM** | 27.6% | **28.7%** |

WAPE is the sum of absolute errors divided by total orders. Ridge is slightly ahead on the ten test weeks, but LightGBM wins all four cross-validation periods, so it is the main model.

**2. How much waste can a better forecast avoid?**
Each forecast gets a safety buffer on top. The comparison is only fair when every forecast serves the same share of demand, because a forecast that is too low wastes little simply by leaving customers unserved.

| Stocking from | Buffer needed to serve 95% | Waste compared with last week's orders |
|---|---:|---:|
| Last week's orders | +70% | |
| 4-week average | +53% | -17.3% |
| Ridge regression | +33% | -57.8% |
| **LightGBM** | +42% | **-59.8%** |

These buffers are set using the test weeks themselves, which a kitchen could not do. Re-setting the buffer every week from the previous ten weeks only, LightGBM still wastes 74.0% less, while serving 97.0% of demand compared with 97.8%.

**3. What drives demand?**
Recent orders of the same meal at the same center set the level. Promotion, discount and price changes move individual weeks: meals promoted by both email and homepage sell about three times their usual volume.

## Dashboard

The Streamlit dashboard is available in English and Indonesian. It covers demand exploration, forecast accuracy, model explanations and an interactive waste simulator with adjustable service level, buffer and cost assumptions.

![Waste simulator page](reports/figures/app_simulator.png)

## Run it

Requires Python 3.11 or newer. On Windows, use `mingw32-make` instead of `make`.

```bash
git clone https://github.com/nabielyr/wastewise.git
cd wastewise
make install
```

Open the dashboard. The data it needs is included in the repository:

```bash
.venv/bin/python -m streamlit run app/Home.py        # Linux, macOS
.venv/Scripts/python -m streamlit run app/Home.py    # Windows
```

Rebuild everything from the raw data, including the download from Kaggle (no account needed):

```bash
make pipeline    # about 5 minutes
```

`make help` lists the individual steps. `make lint` and `make test` run the same checks as CI.

## How it works

1. **Data.** 456,548 weekly records from the [Food Demand Forecasting](https://www.kaggle.com/datasets/kannanaikkal/food-demand-forecasting) dataset: 145 weeks, 77 centers, 51 meals.
2. **Features.** 47 inputs built from past orders, prices, discounts, promotions and averages across the network. Orders are only used up to the week before the forecast, and tests check this.
3. **Models.** LightGBM and Ridge regression, compared with simple baselines. The last ten weeks are held out for the final test.
4. **Simulation.** Stock is the forecast plus a buffer. What is left over counts as waste, and what is missing counts as unmet demand.

More detail: [methodology](docs/methodology.md), [decision log](docs/decisions.md), [data dictionary](docs/data_dictionary.md) and the [notebooks](notebooks).

## Limitations

- **Waste is simulated, not measured.** The dataset records orders, not what was prepared or thrown away.
- Leftovers are assumed to be discarded each week, and unmet orders are lost.
- Order counts appear to have been rescaled by the data provider, so percentages are more meaningful than absolute portions.
- Prices have no stated currency. Ingredient cost (35% of price) and portion weight (400 g) are assumptions that can be changed in the dashboard.
- The data covers one company and the final test covers ten weeks. Forecasts look one week ahead only.

## Repository

```
app/          Streamlit dashboard (Home.py, views, components, translations)
data/app/     Small data files used by the dashboard
docs/         Methodology, decision log, data dictionary, project plan
notebooks/    Exploration, baselines, modeling, evaluation, waste simulation
reports/      Result tables and figures
src/wastewise/
  data/         Download, loading, cleaning, validation
  features/     Feature engineering
  models/       Baselines, training, tuning, evaluation, explanations
  simulation/   Stocking policies, waste, cost, buffer optimization
tests/        Automated tests
```

## Author

Muhammad Nabiel Yandra, Information Systems student at Universitas Brawijaya. [Portfolio](https://nabielyr.github.io) · [GitHub](https://github.com/nabielyr)

Code is released under the [MIT License](LICENSE). The dataset is licensed separately under DbCL 1.0.
