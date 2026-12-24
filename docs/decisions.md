# Decision Log

Technical decisions for WasteWise, newest at the bottom. Each entry records what was decided and why,
so later phases (and the README) can point back here.

## Template

```
### D-XXX: <short title>
- Date: YYYY-MM-DD
- Phase / step: <e.g. 4.1>
- Decision: <what was decided>
- Reason: <why>
- Alternatives considered: <what else, and why not>
```

---

### D-001: Local Python 3.12 with plain venv
- Date: 2026-11-17
- Phase / step: 0.4
- Decision: Support `requires-python >=3.11`; develop locally on Python 3.12 in a `.venv` created with `python -m venv`.
- Reason: Only Python 3.12 is installed on the dev machine and `uv` is not available. Nothing in the stack needs 3.11 specifically.
- Alternatives considered: Installing Python 3.11 or `uv` (extra setup for no practical gain). CI will test 3.11 and 3.12.

### D-002: Makefile run through mingw32-make on Windows
- Date: 2026-11-17
- Phase / step: 0.9
- Decision: Keep a portable `Makefile` (all commands go through `$(PY) -m ...`, venv path picked by `$(OS)`) and run it with `mingw32-make` on Windows.
- Reason: GNU `make` is not on PATH, but `mingw32-make` from MSYS2 is. The same Makefile works unchanged on Linux CI.
- Alternatives considered: Installing GNU make, or a Python task runner (adds a dependency, diverges from the plan).

### D-003: Normalize line endings to LF
- Date: 2026-11-17
- Phase / step: 0.2
- Decision: Add `.gitattributes` with `* text=auto eol=lf`.
- Reason: Development happens on Windows while CI runs on Linux; consistent endings keep diffs and pre-commit hooks clean.
- Alternatives considered: Relying on each machine's `core.autocrlf` setting (not reproducible).

### D-004: PLAN.md checkboxes for 0.1 to 0.10 ticked retroactively
- Date: 2026-11-22
- Phase / step: 0.11
- Decision: `docs/PLAN.md` was added in step 0.11, so steps 0.1 to 0.10 are ticked in that same commit.
- Reason: The file did not exist earlier, so the "tick in the same commit" rule could only start from 0.11.
- Alternatives considered: None.

### D-005: Anonymous Kaggle download as fallback
- Date: 2026-11-24
- Phase / step: fix after 1.1
- Decision: When no Kaggle credentials are configured, `download.py` downloads the dataset through `python -m kaggle` without logging in. Credentials are only required if that fails.
- Reason: `kannanaikkal/food-demand-forecasting` is public (license DbCL-1.0) and the Kaggle CLI allows logged-out downloads. The Python library only permits anonymous access when it runs as the CLI, so the fallback shells out to it. Verified: the download produces `train.csv`, `fulfilment_center_info.csv`, `meal_info.csv`, `test.csv` (plus `sample_submission.csv`, unused).
- Alternatives considered: Requiring a token for everyone (blocks reproducibility for no benefit on a public dataset).

### D-006: Cleaning rules
- Date: 2026-11-30
- Phase / step: 3.1
- Decision: (1) Drop rows only for hard validity violations (missing key/price/target, non-positive price or orders, promo flag outside 0/1, duplicated week-center-meal key). The real data has none, so no rows are dropped. (2) Keep extreme orders. (3) Do not fill missing weeks with 0. (4) Flag rows with `checkout_price / base_price < 0.2` as `price_anomaly` (4 rows) instead of deleting them. (5) Drop the `id` column.
- Reason: EDA showed extremes are real, coordinated demand spikes (e.g. meal 2290 in week 5 across centers); deleting them would hide demand the business had to serve. Missing weeks cannot be told apart from "meal not offered", so a 0 would be an invented observation. The 0.2 threshold isolates the clearly implausible prices (e.g. 2.97 vs base 316.25) while leaving genuine deep discounts (ratio 0.3 to 0.5) untouched. `id` carries no information.
- Alternatives considered: Winsorising orders (distorts the target the waste simulation is evaluated on); zero-filling gaps (biases forecasts downward for low-volume series); dropping anomalies (only 4 rows, flag keeps the option open for the model).

### D-007: Forecast horizon and validation scheme
- Date: 2026-12-02
- Phase / step: 4.1
- Decision:
  - **Horizon**: 1 week ahead. The forecast for week t is made at the end of week t-1, so demand features may use observed orders up to week t-1 only. Price, discount and promotion flags of week t are allowed, because the business sets them before the week starts.
  - **Evaluation is one-step-ahead**: in validation and holdout, each week's forecast uses the actual orders of the previous weeks (rolling origin), which matches weekly planning in a kitchen.
  - **Split by week, never by row**: train = weeks 1 to 125, validation = weeks 126 to 135 (10 weeks), holdout = weeks 136 to 145 (last 10 weeks, `HOLDOUT_WEEKS`). Holdout is touched only for the final comparison of models and stocking policies.
  - **Cross validation (step 6.3)**: expanding window inside weeks 1 to 135, several folds of 10 validation weeks each, training always on all weeks before the fold.
  - **Lags by week number**: a lag of k means "orders in week t-k of the same series", looked up by week, so gaps produce NaN instead of borrowing an older week.
- Reason: A 1-week horizon is the natural planning cycle for weekly orders and keeps the waste simulation simple (prepare once per week). Random row splits would leak future demand through lag features and overstate accuracy. 10 holdout weeks give 32,821 evaluation rows from 3,547 active series (validation: 32,820 rows; train: 390,907 rows), enough for stable segment-level metrics.
- Alternatives considered: Multi-week horizons (more realistic for ingredient procurement, left as future work because lags would need recursive forecasting); a single random split (leaks); a holdout of 52 weeks (would remove a third of the training history).

### D-008: LightGBM hyperparameters from a budgeted random search
- Date: 2026-12-09
- Phase / step: 6.4
- Decision: Use `learning_rate=0.03, num_leaves=127, min_data_in_leaf=20, feature_fraction=0.6, lambda_l2=1.0` (stored in `reports/best_params.json`). In final training the number of rounds comes from early stopping on validation (max 2000); in CV it was fixed at 600.
- Reason: 12 random configurations were scored by mean WAPE over 4 expanding-window folds (validation weeks 96-105, 106-115, 116-125, 126-135; holdout untouched). The best reached CV WAPE 0.2866 vs 0.2927 for the starting parameters with 300 rounds. The top five configurations lie within 0.004 of each other, well inside the fold-to-fold standard deviation (about 0.023), so the gain is modest and the model is not very sensitive to these settings. All configurations under-forecast on average (CV bias -8% to -10%).
- Alternatives considered: Optuna or a larger grid (the spread between configurations suggests little to gain for the extra compute; can be added later).

### D-009: Default waste cost assumptions
- Date: 2026-12-14
- Phase / step: 8.3
- Decision: Value one wasted portion at `checkout_price x 0.35` (ingredient cost ratio) and weigh it at 0.4 kg. Keep money in the dataset's "price units" (`price_to_currency = 1.0`). All three are parameters of `CostAssumptions` and are exposed in the dashboard.
- Reason: The data has no cost, weight or currency information. A food cost of roughly 28% to 35% of the menu price is a common restaurant rule of thumb; 0.35 is the upper end of that range, so absolute cost savings are on the high side (percentage savings do not depend on it). 0.4 kg is a typical single meal portion. Labelling money as price units avoids a false claim that values are in Rupiah or any other currency.
- Alternatives considered: Using the full checkout price as cost (overstates waste, because the price includes margin, taxes and delivery); reporting only portions (less tangible for the business case).
- Caveat: `num_orders` appears to be rescaled (steps of about 13.4), so one simulated "portion" is one unit of the rescaled data, not necessarily one real meal.

### D-010: Comparing stocking policies at equal service level
- Date: 2026-12-16
- Phase / step: 8.7
- Decision: The headline waste comparison uses a target **fill rate of 95%** (share of demand served). Each policy's buffer (`stock = forecast x (1 + buffer)`) is found by bisection. Two versions are reported: (1) **validation-tuned**: buffer chosen on weeks 126-135 with models trained on weeks 1-125, then applied unchanged to the holdout (honest out-of-sample); (2) **equal-service reference**: buffer chosen on the holdout itself so every policy hits exactly the same fill rate (isolates forecast accuracy, but in-sample).
- Reason: At buffer 0 an under-forecasting model looks great on waste only because it stocks out more, so buffer-0 comparisons mix accuracy and bias. Fixing the service level makes the policies comparable. The validation-tuned version shows what a business would actually get, including the risk that a buffer learned on one period over- or under-shoots on the next; the reference version shows the pure accuracy effect.
- Observed: validation-tuned buffers did not transfer evenly (for a 90% target, holdout fill rate was 95.6% for naive but 92.2% for LightGBM), because the validation weeks were harder for the naive forecast. At exactly 95% fill rate on the holdout, LightGBM wastes 59.8% and Ridge 57.8% less than naive.
- Alternatives considered: Cycle service level (share of weeks without any stockout) as the target (supported by `buffer_for_target(metric=...)`, but fill rate is closer to "customers served"); per-series buffers (more realistic, left for future work).

### D-011: LightGBM stays the main model, based on paired cross validation
- Date: 2026-12-18
- Phase / step: audit of 6.5 and 7.5
- Decision: Keep LightGBM on `log1p(num_orders)` as the main model and Ridge as the transparent comparison model. Do not switch to a Tweedie objective.
- Reason: The earlier conclusion that Ridge matches or beats LightGBM rested on one holdout window. On the 4 expanding-window folds inside weeks 1-135 (`models/compare.py`, 319 rounds, `reports/cv_model_comparison.csv`), LightGBM beats Ridge in all 4 folds (mean WAPE 0.287 vs 0.311; naive 0.433). The holdout, where Ridge is 0.006 WAPE ahead, is the exception. A Tweedie objective on raw orders is a tie (0.286, better in 2 of 4 folds) with less under-forecasting (bias -4.7% vs -8.6%) but a worse RMSLE (0.504 vs 0.490); because the stocking buffer already absorbs bias, the gain does not justify changing every downstream result.
- Alternatives considered: A Ridge and LightGBM average in log space (WAPE 0.291, no better than LightGBM alone).
- Caveat: Hyperparameters were tuned on these same folds and only for LightGBM, which favours it slightly. The default LightGBM parameters also beat Ridge on average (0.293, step 6.3).

### D-012: Weekly re-tuned buffer as the operational estimate
- Date: 2026-12-19
- Phase / step: audit of 8.7
- Decision: Add a third stocking comparison to D-010. Before each holdout week the buffer is re-tuned on the previous 10 weeks (same length as the validation window). A 6-week window was computed alongside it and both are always reported, because the choice moves the result by about 4 points. The headline stays the equal-service 95% result (59.8%), and the weekly re-tuned result is reported next to it.
- Reason: A buffer fixed once on validation over-served badly, while the equal-service buffer uses holdout demand. Weekly re-tuning is out-of-sample and is what a kitchen could run. Result: LightGBM wastes 74.0% less than naive (fill rates 97.0% vs 97.8%), or 69.8% with a 6-week window (96.7% vs 96.8%). This also corrects an earlier note that called 59.8% an upper bound; it is the more conservative number.
- Alternatives considered: Making the weekly result the headline (higher number, but service levels are not exactly equal across policies).

### D-013: Dashboard pages live in app/views, routed by st.navigation
- Date: 2026-12-23
- Phase / step: fix after 9.11
- Decision: `app/Home.py` is the router (`st.navigation`) and page content lives in `app/views/`, not in `app/pages/` as first planned.
- Reason: The router gives translated page names and keeps the language choice while navigating. Streamlit also treats a folder called `pages` as automatic navigation, so opening a direct link such as `/overview` ran the page without the router: raw file names in the menu and no language toggle.
- Alternatives considered: Streamlit's automatic `pages/` navigation (page names cannot be translated).
