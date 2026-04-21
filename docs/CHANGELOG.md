# Changelog

## v0.3.0 — April 2026 · Research-grade upgrade

Four major capabilities added on top of the v0.2.0 correctness sweep, putting
the project on par with the dissertation's technical stack and a data team's
ops expectations.

### 1. Temporal Fusion Transformer forecaster

- New `forecasting/tft.py` — compact but faithful TFT in PyTorch
  - Gated Residual Networks, Variable Selection Network
  - LSTM encoder + multi-head self-attention over hidden sequence
  - Per-quantile output heads trained with pinball loss
  - Early stopping with validation split, feature-wise z-score scaling
  - Enforces monotonic quantiles via row-wise sort
- Exposes `variable_importance()` for interpretability
- Plugs into the existing `QuantileForecastModel` interface; swap via
  `forecast.backend: tft` in `configs/base.yaml`
- `forecasting/loader.py` routes backtest / monitor / ablation to the right
  backend transparently

### 2. Distributional Soft Actor-Critic policy

- New `policy/dsac.py` — full DSAC with risk-adjusted action selection
  - Distributional critic: quantile regression over N atoms per action
  - Huber-quantile loss, soft target updates, entropy-regularised actor
  - Risk parameter `risk_level ∈ [0,1]` maps to τ-quantile for action selection
  - New `BatteryEnv` wraps the scored forecast dataframe as a Gym-like env
- Plugs into the existing `DispatchPolicy` interface
- New CLI commands `train-dsac` and `backtest-dsac`
- `run_backtest()` now accepts an arbitrary policy via `policy=` kwarg

### 3. Real EMI + NASA POWER ingestion

- New `data/emi.py` — historical data fetch from EA EMI + NASA POWER
- Schema normalisation with defensive column matching
- Graceful fallback to synthetic data when offline — same CSV schema
  either way
- New CLI command `ingest-emi --months-back N`

### 4. MLflow tracking

- New `tracking/` package with a tiny wrapper around MLflow
- Optional import: no-op when MLflow isn't installed
- Instruments `train-forecast`, `train-dsac`, `backtest`, `backtest-dsac`,
  `ablate` with params, metrics, tags, artefacts
- Four experiments: `-forecast`, `-backtest`, `-dsac`, `-ablation`

### 5. Streamlit dashboard

- New `dashboard/app.py` — 5 tabs: Overview, Dispatch, Scenarios & Ablation,
  Monitoring, Forecast drivers
- Pulls all artefacts from `data/outputs/` and handles missing ones gracefully

### Tests (21/21 passing)

7 new tests added covering the v0.3.0 surface:

- `test_tft_fit_predict_monotonic_quantiles`
- `test_tft_variable_importance_sums_to_one_ish`
- `test_dsac_trains_and_produces_valid_decisions`
- `test_dsac_policy_integrates_with_backtester`
- `test_mlflow_wrapper_survives_with_or_without_mlflow`
- `test_emi_first_present_handles_case_and_missing`
- `test_emi_fallback_produces_valid_raw_csvs`

### Config additions

- `forecast.backend: gbr | tft`
- `forecast.tft` block
- `dsac` block

### Dependency split

`pyproject.toml` optional-dependencies groups: `[deep]`, `[tracking]`,
`[dashboard]`, `[all]`, `[dev]`. Base install stays lean; heavy deps opt-in.

---

## v0.2.0 — April 2026 correctness + governance sweep

A thorough static + empirical review of v0.1.0 surfaced ten correctness bugs
(one of which was only visible at runtime) and four capability gaps relative
to the senior data scientist remit. All are closed here, with regression tests
locking each invariant.

### Bugs fixed

| # | Bug | Fix |
|---|---|---|
| 1 | `p50` quantile model used `loss="squared_error"` — fits the conditional mean, not the median, and biases right-skewed price forecasts upward | All three quantiles now use `loss="quantile"` with the appropriate `alpha` |
| 2 | Round-trip efficiency applied inconsistently — reward assumed battery-side energy while `next_soc` used grid-side. Profit was mis-reported by a factor of ~0.9 | Reward uses the grid-side convention throughout; documented in docstrings |
| 3 | `inference_view` was identical to `train_view` (both filtered on `target IS NOT NULL`), so the live API never saw the newest row | Removed the target-null filter from `inference_view.sql` |
| 4 | Magic `0.05` multiplier on reserve revenue with no docstring | Renamed `reserve_capacity_factor`, moved to config with explanation |
| 5 | When both charge and discharge cleared their thresholds, the policy picked by evaluation order (discharge always won) | Pick the action with the larger margin above its threshold |
| 6 | Pipeline SQL paths were CWD-relative so tests failed when run outside the repo root | SQL directory is now resolved relative to the installed package, overridable via config |
| 7 | A metric called `daily_sharpe` was neither daily nor a Sharpe ratio (hourly P&L in dollars, no risk-free rate, no capital base) | Renamed `pnl_vol_ratio_annualised` with a docstring explaining what it is and is not |
| 8 | Quantile crossings could occur (p50 > p90 on wide forecasts) | Row-wise `np.sort` of predicted quantiles inside `predict()` |
| 9 | **Unit mismatch in scoring (newly discovered).** `future_upside` was $/MWh but `degradation` was total-$ for a 50 MWh move. The score could never beat the threshold, so the agent charged 0.0% of the time | All score terms are in $/MWh; operating penalty is amortised per MWh moved |
| 10 | Policy sized actions without checking SoC headroom, triggering the guardrail override on ~12% of steps | Action size is capped at available SoC headroom (both charge and discharge) |

Empirical impact of the combined fixes on the synthetic sample data:

| metric                   | v0.1.0 | v0.2.0 |
|--------------------------|-------:|-------:|
| test MAE                 |  13.18 |  11.58 |
| action_share_charge      |   0.0% |  13.0% |
| action_share_discharge   |   0.3% |  13.6% |
| equivalent_cycles        |   0.13 |  18.58 |
| guardrail_violations     |    189 |      0 |
| realised P&L (test, NZ$) |  4,717 | 49,788 |

### Gaps closed

- **Forecast interpretability** — added `QuantileGBRForecaster.feature_importance()` returning a per-quantile importance table, plus the `feature-importance` CLI command.
- **Ablation** — added `backtesting/ablation.py` with six variants (`full`, `no_degradation`, `no_reserve`, `point_forecast`, `static_risk`, `no_fallback`) and the `ablate` CLI command. The `point_forecast` row gives the quantitative case for probabilistic forecasting.
- **Rolling retrain loop** — added `retraining/rolling.py` performing walk-forward training with per-fold drift and retrain-trigger flags, plus the `rolling-retrain` CLI command.
- **Ramp-rate constraint** — `clip_power_to_constraints` now respects `max_ramp_mw`, and `PolicyState` tracks the previous dispatch between steps.

### Tests added (7 regressions)

- `test_policy_actually_charges_on_predictable_swing` — catches bug #9
- `test_simulator_round_trip_efficiency_bounded` — catches bug #2
- `test_quantile_ordering_is_monotonic` — catches bugs #1 and #8
- `test_feature_importance_available` — covers the interpretability API
- `test_soc_headroom_sizing_prevents_frequent_guardrail` — catches bug #10
- `test_policy_tie_break_is_deterministic_and_margin_based` — catches bug #5
- `test_next_soc_respects_efficiency_signs` — defensive check on bug #2
- `test_clip_power_ramp_limit` — ramp-rate gap closure

### Minor

- Pyproject author corrected (Jayden Xia, not Pring).
- README rewritten — removed unbacked claims ("feature importance", "calibration") and replaced with a section that accurately lists what is implemented. Added the illustrative ablation table.
