# Alignment to the Senior Data Scientist JD

Explicit mapping from the Meridian / energy-sector Senior Data Scientist job description to what this repository ships.

## 1. Full model lifecycle

| JD phrase | Evidence in repo |
|---|---|
| feature engineering | `sql/build_feature_mart.sql` (lags, rolling stats, calendar, target) |
| model selection | `forecasting/model.py` with pluggable `QuantileForecastModel` interface |
| validation | `forecasting/metrics.py` (pinball loss, interval coverage, MAE/RMSE/sMAPE) |
| deployment support | `services/api.py` FastAPI, `Dockerfile`, `docker-compose.yml` |
| ongoing monitoring | `monitoring/drift.py`, `monitoring/reporting.py` (PSI, KS, retrain flags) |
| maintenance | `retraining/rolling.py` walk-forward loop + `champion_challenger.py` promotion rule |

## 2. Interpretable, maintainable, scalable models

- `forecasting/model.py::feature_importance()` returns per-quantile driver tables
- Every decision carries `reason_codes` and a `risk_level` label
- Threshold fallback policy (`policy/fallback.py`) gives an interpretable backup path when forecast confidence is low
- Score function is documented as $/MWh so config thresholds are interpretable
- Pluggable interfaces (`forecasting/interfaces.py`, `policy/interfaces.py`) mean TFT or DSAC can be swapped in without touching orchestration

## 3. Business-critical decision support

- Decision dict includes `action`, `energy_mw`, `reserve_mw`, `confidence`, `risk_level`, `fallback_used`, `reason_codes`, `next_soc` — everything a dispatcher needs to audit a recommendation
- Guardrails override unsafe actions and tag them with `SOC_GUARDRAIL_OVERRIDE`
- Scenario evaluation (`backtesting/scenarios.py`) reports performance in extreme spikes, winter peaks, latency events, and partial-availability windows, not just averages

## 4. Python + complex SQL

- Python throughout (typed, mypy-friendly dataclasses, no implicit globals)
- DuckDB-backed warehouse with window functions (`LAG`, `AVG OVER`, `STDDEV_SAMP OVER`, `LEAD`), CTEs, multi-source joins, views separating train and inference
- `sql/` directory is a separate layer so a data engineer can extend it without touching Python

## 5. Cross-functional delivery readiness

- README, architecture doc, model card, operations runbook, changelog — all in `docs/`
- CLI commands are thin wrappers over pipeline functions so the same code paths run from a terminal, Airflow, or any orchestrator
- Config-driven (`configs/base.yaml`) so non-engineers can retune thresholds and risk levels without editing code
- CI runs linting + tests on every push (`.github/workflows/ci.yml`)

## 6. Growth mindset / rigor

- `docs/CHANGELOG.md` documents ten bugs found and fixed, eight of them with regression tests that lock them down
- Ablation output (`backtesting/ablation.py`) produces a public-facing table comparing six design variants, letting a reviewer see the marginal value of each choice
- Rolling retrain loop surfaces drift at each fold and gives an explicit retrain signal per window
