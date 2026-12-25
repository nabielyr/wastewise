# Methodology

How WasteWise turns weekly order history into forecasts, and forecasts into stocking decisions.
All numbers come from the result tables in `reports/`, which `make pipeline` rebuilds from the raw data.

## 1. Data

- Source: Kaggle `kannanaikkal/food-demand-forecasting` (Genpact / Analytics Vidhya hackathon), see
  `docs/data_dictionary.md`.
- Grain: one row per week, fulfilment center and meal. 456,548 rows, weeks 1 to 145, 77 centers,
  51 meals, 3,597 center-meal series.
- Cleaning (`src/wastewise/data/clean.py`, D-006): no rows are dropped (the data has no nulls,
  duplicates or invalid values), extreme orders are kept as real demand spikes, missing weeks are not
  filled with 0, and 4 rows with `checkout_price / base_price < 0.2` are flagged as `price_anomaly`.
- Validation (`src/wastewise/data/validate.py`) checks schema, value ranges, duplicate keys and week order
  on every dataset a pipeline stage writes.

## 2. Forecasting task

- **Horizon**: 1 week ahead (D-007). The forecast for week t is made at the end of week t-1.
- **Information allowed**: orders up to week t-1; price, discount and promotion flags of week t (they are
  set before the week starts). Leakage tests in `tests/test_features_leakage.py` check this.
- **Target**: `num_orders`, modelled as `log1p(num_orders)` because the raw target is highly skewed
  (skewness 6.93 raw vs -0.02 after log1p). Predictions are transformed back with `expm1`.
- **Split by week**: train weeks 1-125 (390,907 rows), validation 126-135 (32,820 rows), holdout 136-145
  (32,821 rows, 3,547 series). The holdout is only used for the final comparison.

## 3. Features

Built in `src/wastewise/features/build.py` (47 model features). Everything that looks back in time is
computed by week number, so a gap in a series yields NaN instead of reaching further back.

| Group | Features |
|---|---|
| Price and discount | checkout and base price, discount (absolute, %), price vs the meal's median price across centers in the same week, price change vs last week, price anomaly flag |
| Promotion | email flag, homepage flag, any promotion, both promotions |
| Own lags | orders in weeks t-1, t-2, t-3, t-4, t-8, t-12, t-52; weeks since the last observation |
| Own rolling stats | mean, std, min, max over weeks t-4..t-1 and t-12..t-1 |
| Network aggregates | mean orders of the same meal (all centers), center (all meals) and category in week t-1 and over t-4..t-1 |
| Identity and location | center, meal, city, region (categorical), center type, category, cuisine, operating area |
| Time | position in a 52-week cycle (with sin/cos), trend index, series age, number of earlier observations |

## 4. Models

| Model | Description |
|---|---|
| `naive` | orders of week t-1 (falls back to the last observed week, then the meal's network mean) |
| `ma4`, `ma12` | mean orders of the previous 4 or 12 weeks |
| `seasonal_naive` | orders of week t-52 |
| `ridge` | Ridge regression on log1p target; log-transformed demand features, median imputation with missing indicators, one-hot categories, standardisation (`models/alternative.py`) |
| `lgbm` | LightGBM, L2 loss on log1p target (equivalent to minimising RMSLE), native categorical features (`models/train.py`) |

**Tuning (D-008)**: 12 random configurations scored by mean WAPE over 4 expanding-window folds inside
weeks 1-135 (validation blocks 96-105, 106-115, 116-125, 126-135). Best: learning rate 0.03, 127 leaves,
min 20 rows per leaf, feature fraction 0.6, L2 1.0, CV WAPE 0.287 (fold std 0.023). The top five
configurations lie within 0.004 WAPE of each other, so results are not sensitive to these settings.

**Final fit**: for the holdout, LightGBM and Ridge are refit on weeks 1-135; LightGBM uses 319 rounds
(the early-stopping optimum on validation).

## 5. Metrics

Implemented in `src/wastewise/models/evaluate.py`, all on the original order scale:

- **WAPE** = sum |forecast - actual| / sum actual. Headline metric: scale-free and volume-weighted, so it
  reflects total portions mis-planned.
- **MAE**, **RMSE** in orders; RMSE weighs large misses on big series.
- **RMSLE**, the original competition metric, weighs relative errors on small series.
- **Bias** = mean(forecast - actual) and **bias %** = sum(forecast - actual) / sum(actual). Positive means
  over-forecasting, which turns into waste; negative means under-forecasting, which turns into stockouts.

## 6. Results (holdout, weeks 136-145)

From `reports/model_comparison.csv` and `reports/bias_correction.csv`:

| Model | WAPE | MAE | RMSE | RMSLE | Bias % |
|---|---:|---:|---:|---:|---:|
| naive | 0.348 | 79.1 | 136.1 | 0.671 | +1.4% |
| ma4 | 0.359 | 81.7 | 162.6 | 0.627 | +4.3% |
| ma12 | 0.382 | 86.8 | 160.5 | 0.624 | +10.2% |
| seasonal naive | 0.534 | 121.3 | 233.5 | 0.804 | +10.8% |
| ridge | 0.270 | 61.4 | 104.3 | 0.482 | -4.2% |
| lgbm | 0.276 | 62.8 | 110.4 | 0.469 | -11.1% |
| lgbm x 1.142 (bias-corrected on validation) | **0.268** | **60.8** | **102.9** | 0.483 | +1.4% |

- Both ML models reduce WAPE by about 21% to 22% compared with the naive baseline, and beat it in every
  category, center type and region.
- LightGBM vs Ridge: on this holdout Ridge has the lower WAPE (0.270 vs 0.276), but on 4 paired
  cross-validation folds (`reports/cv_model_comparison.csv`) LightGBM wins every fold (mean WAPE 0.287 vs
  0.311, naive 0.433). LightGBM is therefore the main model (D-011). On the holdout it wins 10 of 14
  categories (55.2% of volume) and loses on Beverages (34.2%) and the highest volume quartile.
- LightGBM systematically under-forecasts (CV -8.9%, validation -12.4%, holdout -11.1%), the expected
  retransformation effect of a log target. Because this bias is stable, a single factor fitted on
  validation (k = 1.142) removes it and gives the lowest WAPE, MAE and RMSE. Applying it only to LightGBM
  is a choice made after seeing the holdout, so it is reported as an experiment. The same correction made
  Ridge worse (WAPE 0.286), because Ridge's validation bias did not repeat on the holdout.
- Errors fall with volume: LightGBM WAPE 0.418 for the lowest quartile of series vs 0.244 for the highest.

## 7. Explainability

- **Gain importance** (`reports/feature_importance.csv`): own rolling statistics 61.1% of total gain, own
  lags 22.3%, price and discount 4.9%, promotion 4.6%, identity and location 4.6%, network aggregates
  1.5%, time 1.0%. Ten features carry 90% of the gain.
- **SHAP** (exact TreeSHAP via LightGBM `pred_contrib`, 5,000 holdout rows, `reports/shap_summary.csv`):
  12-week mean (24.4% of mean |SHAP|) and last week's orders (17.2%) set the level; meal and center
  identity adjust it; promotion flags, discount and price change move individual weeks. SHAP values add up
  exactly to the log prediction (max reconstruction error 3e-11).
- Large promotions still tend to be under-forecast (example in `notebooks/04_evaluation.ipynb`).

## 8. Waste simulation

The dataset has no waste column, so waste is simulated (`src/wastewise/simulation/`). For every week, center
and meal in the holdout:

- `stock = ceil(forecast x (1 + buffer))`
- `waste = max(stock - actual, 0)`, assumed to be thrown away at the end of the week
- `unmet demand = max(actual - stock, 0)`, assumed to be lost

A **policy** is one forecast plus one buffer. Two rates describe the outcome: the **fill rate** (share of
demand served) and the **waste rate** (share of prepared portions thrown away).

### Why policies are compared at the same fill rate

A forecast that is too low wastes little because it prepares too little. Without a buffer, LightGBM wastes
53.9% less than the naive policy but leaves 15.3% more orders unserved. Ridge is better on both counts
(36.4% less waste, 7.3% fewer unserved orders). Because buffer 0 mixes accuracy with bias, the main
comparison gives each policy the buffer it needs to serve the same share of demand (D-010).

### Result at a 95% fill rate

From `reports/sim_policies_equal_service_95.csv`:

| Policy | Buffer | Fill rate | Waste rate | Waste vs naive |
|---|---:|---:|---:|---:|
| naive | +70.4% | 95.0% | 45.1% | 0.0% |
| moving average (4w) | +52.8% | 95.0% | 40.4% | -17.3% |
| ridge | +33.3% | 95.0% | 25.7% | -57.8% |
| lightgbm | +41.9% | 95.0% | 24.8% | -59.8% |

At a 90% fill rate the reduction is smaller: 49.9% for LightGBM and 47.9% for Ridge. The advantage grows with
the service level because the naive forecast needs ever larger buffers to cover its biggest misses.

### How the buffer is chosen

The table above sets the buffer on the holdout itself. That makes the comparison like for like, but a kitchen
could not do it. Two out-of-sample versions show what happens in practice:

| Buffer set on | naive fill rate | lightgbm fill rate | lightgbm waste vs naive |
|---|---:|---:|---:|
| The holdout (equal service) | 95.0% | 95.0% | -59.8% |
| The previous 10 weeks, every week | 97.8% | 97.0% | -74.0% |
| The previous 6 weeks, every week | 96.8% | 96.7% | -69.8% |
| Validation weeks 126-135, once | 98.6% | 97.3% | -79.1% |

- Re-setting the buffer every week is the realistic version (D-012,
  `reports/sim_policies_rolling_95.csv`). All policies end up above the 95% target.
- A buffer fixed once transfers badly: the validation weeks were spikier for the naive forecast, so its buffer
  came out at +208.6% and it served far more than intended. The 79.1% therefore overstates the benefit.
- 59.8% is used as the headline because service is exactly equal there. It is also the lowest of the four.

### Cost and weight

One wasted portion is valued at `checkout_price x 0.35` and weighed at 0.4 kg (D-009). Both are assumptions,
because the data has no costs or weights, and both can be changed in the dashboard. The percentage reduction
does not depend on them.

## 9. Limitations

**Data**
- One company, 145 weeks, and no calendar dates, holidays or weather.
- Order counts appear to have been rescaled (values move in steps of about 13.4, with a floor at 13), so
  forecasts and waste are in rescaled units. Percentages are more reliable than absolute portions.
- Prices have no stated currency, so money is reported in price units.
- Orders are not the same as demand: if a meal was sold out, the missing orders are not in the data.

**Forecast**
- One week ahead only. Buying ingredients often needs a longer lead time.
- Weeks without a record are treated as unknown, not as zero orders, and are not evaluated.
- The headline accuracy comes from ten weeks. Cross-validation on four earlier periods supports the ranking of
  the models, but hyperparameters were tuned on those same periods and only for LightGBM.
- Large promotions tend to be under-forecast.

**Simulation**
- Waste is simulated, never observed. There is no data on what was actually prepared, stored, donated or
  thrown away.
- Everything left at the end of a week is discarded. Food that keeps longer would be wasted less, food that
  spoils within days would be wasted more.
- Customers who find a meal sold out do not switch to another one.
- One buffer applies to the whole network. At the 95% target, LightGBM's fill rate ranges from 85.1% (Biryani)
  to 97.6% (Rice Bowl), so buffers per category or series would spread service more evenly.
- The naive policy stands in for current practice. How the company really plans its stock is unknown.
