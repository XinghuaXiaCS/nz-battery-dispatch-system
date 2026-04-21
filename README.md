# NZ Battery Dispatch Decision Support System

Production-oriented reference project for **probabilistic electricity-price forecasting** and **risk-aware battery dispatch** in the New Zealand electricity market. Translates a research arbitrage framework into a decision-support system that a utility's data team could own and operate.

> **Status:** all 11 CLI commands run end-to-end.
> **Tests:** 21/21 passing (14 regression + 7 v0.3.0 additions).

## What's inside

### Forecasting
- **Quantile Gradient-Boosted baseline** (sklearn) — fast, interpretable, p10/p50/p90 with monotonic enforcement and per-quantile feature importance
- **Temporal Fusion Transformer** (PyTorch) — full TFT with Gated Residual Networks, Variable Selection Network, LSTM encoder, multi-head attention, pinball-loss quantile heads
- Both models share one `QuantileForecastModel` interface; swap via `forecast.backend: gbr | tft` in config

### Dispatch policy
- **Rule-based engine** — $/MWh-consistent scoring, SoC-headroom-aware sizing, dynamic risk manager (defensive / conservative / balanced), reason codes, fallback, ramp-rate and transmission constraints
- **Distributional Soft Actor-Critic** (PyTorch) — risk-adjusted RL policy with quantile-regression critic, τ-quantile action selection, entropy regularisation, soft target updates
- Both implement `DispatchPolicy` so the simulator / ablation / monitor work with either

### Data layer
- **Synthetic NZ-style generator** — one command, runs fully offline
- **Real EMI ingestion** (`data/emi.py`) — pulls historical Final Pricing, Grid Offtake, Generation, Reserves from the Electricity Authority portal plus NASA POWER weather; falls back to synthetic if offline
- **DuckDB warehouse** with window-function lags / rolling stats / train+inference views

### Ops & observability
- **MLflow tracking** — experiments `-forecast`, `-backtest`, `-ablation`, `-dsac`, with params, metrics, and model artefacts (optional import)
- **Streamlit dashboard** — 5 tabs (Overview / Dispatch / Scenarios+Ablation / Monitoring / Drivers)
- **Monitoring report** — PSI+KS drift, pinball loss, interval coverage, action distribution, guardrail counts, retrain flag
- **Rolling retrain** — walk-forward folds with drift-triggered retrain flags
- **Champion–challenger** promotion rule

## Architecture

```
   raw CSVs (synthetic OR real EMI)
           │
           ▼
   DuckDB warehouse ──▶ SQL feature mart
           │
           ▼
   quantile forecaster ── (GBR | TFT) ─┐
           │                           │ pred_p10/p50/p90
           ▼                           │
   dispatch policy ── (rule-based | DSAC)
           │
           ▼
   backtest ──▶ scenarios ──▶ ablation
           │
           ▼
   monitor ──▶ retrain trigger ──▶ champion/challenger
           │
           ▼
   MLflow tracking + Streamlit dashboard + FastAPI
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all,dev]"          # includes torch, mlflow, streamlit

# Data
python -m nz_battery_dispatch.cli bootstrap-sample-data
# or:  python -m nz_battery_dispatch.cli ingest-emi --months-back 3

# Build warehouse + train forecaster (pick one)
python -m nz_battery_dispatch.cli build-warehouse
python -m nz_battery_dispatch.cli train-forecast        # GBR (fast)
# Set forecast.backend: tft in configs/base.yaml for TFT

# Analyse
python -m nz_battery_dispatch.cli backtest              # rule-based policy
python -m nz_battery_dispatch.cli monitor
python -m nz_battery_dispatch.cli ablate
python -m nz_battery_dispatch.cli rolling-retrain
python -m nz_battery_dispatch.cli feature-importance

# Distributional RL policy (optional)
python -m nz_battery_dispatch.cli train-dsac
python -m nz_battery_dispatch.cli backtest-dsac

# Serve
uvicorn nz_battery_dispatch.services.api:app --reload   # FastAPI on :8000
streamlit run src/nz_battery_dispatch/dashboard/app.py  # Dashboard on :8501
mlflow ui --backend-store-uri file:./mlruns             # Tracking on :5000
```

All commands accept `--config configs/base.yaml`. Switching between GBR and TFT is one line:

```yaml
forecast:
  backend: gbr    # or: tft
```

Switching between rule-based policy and DSAC is done by choosing `backtest` or `backtest-dsac` — both write to the same output directory and the dashboard picks up whichever is present.

## Repository structure

```
.
├── configs/base.yaml
├── sql/
├── src/nz_battery_dispatch/
│   ├── data/              # sample_data, emi ingestion, warehouse, DQ checks
│   ├── forecasting/       # GBR model, TFT model, interfaces, loader, metrics, training
│   ├── policy/            # rule-based engine, DSAC, constraints, reason codes, fallback
│   ├── backtesting/       # simulator, scenarios, ablation
│   ├── monitoring/        # drift + report
│   ├── retraining/        # rolling-origin + champion/challenger
│   ├── tracking/          # MLflow wrapper
│   ├── dashboard/         # Streamlit app
│   ├── orchestration/     # pipeline wiring
│   ├── services/          # FastAPI
│   └── cli.py
├── tests/                 # 21 tests
├── docs/
├── Dockerfile + docker-compose.yml
├── Makefile
└── .github/workflows/ci.yml
```

## Design decisions worth calling out

- **Two forecaster backends behind one interface.** The GBR baseline is the fast default; TFT is the research-grade choice. Same pipeline, same SQL, same monitoring — swap via config.
- **Two policy backends behind one interface.** The rule-based engine is maintainable and auditable (reason codes, guardrails). DSAC is risk-adjusted and learns from data. The simulator accepts either.
- **Quantile regression for all three levels** (p10, p50, p90) with monotonicity enforced post-prediction. Squared-error on p50 biases right-skewed price forecasts toward the mean.
- **Grid-side energy convention everywhere** — reward function and SoC update share the same convention so round-trip efficiency is applied exactly once. A regression test asserts `discharged_MWh / charged_MWh ≤ 0.95`.
- **Per-MWh scoring units** — spread thresholds, degradation cost, and amortised operating penalty all live on the same $/MWh scale as the forecast quantiles, so config thresholds are interpretable.
- **SoC-headroom-aware sizing** — action size is capped by available headroom. Guardrail overrides are a safety net, not routine.
- **Ramp-rate limiting** — dispatch cannot swing by more than `max_ramp_mw` per step.
- **Real EMI integration with graceful fallback** — the same pipeline works offline on synthetic data or online against the Electricity Authority portal.

## Example recommendation (rule-based engine)

```json
{
  "timestamp": "2024-06-22T08:00:00",
  "region": "CNI",
  "current_price": 142.18,
  "forecast": { "p10": 132.5, "p50": 148.2, "p90": 166.7 },
  "decision": {
    "action": "discharge",
    "energy_mw": 33.25,
    "reserve_mw": 15.0,
    "risk_level": "balanced",
    "confidence": 0.74,
    "fallback_used": false
  },
  "reason_codes": [
    "MEDIAN_PRICE_ABOVE_CURRENT",
    "UPSIDE_OPTIONALITY_PRESENT",
    "RESERVE_OPTION_ACTIVE",
    "SOC_AVAILABLE",
    "ACTION_DISCHARGE"
  ]
}
```

## Illustrative ablation (synthetic data, ~3-month test window)

| variant        | arbitrage_rev | cycles | P&L/vol (ann.) |
|----------------|--------------:|-------:|---------------:|
| full           |        80,015 |   18.5 |           3.23 |
| point_forecast |    **52,647** |   11.0 |           2.97 |
| no_reserve     |        81,570 |   18.5 |           3.29 |
| static_risk    |        89,466 |   20.0 |           3.52 |
| no_degradation |        93,288 |   26.0 |           5.89 |

**Takeaway:** collapsing probabilistic forecasts to a point forecast loses **~34% of arbitrage revenue** — direct quantitative support for the quantile-regression / TFT approach.

## Notes on scaling up

- The bundled dataset is **synthetic**. Point at real data via `ingest-emi` or by replacing `data/raw/*.csv` with EMI exports.
- The default **DSAC** settings (20 episodes, 20k buffer) run in ~1 min and produce an under-trained policy. For a real comparison raise to 100+ episodes and 10⁵+ buffer (see `dsac:` block in `configs/base.yaml`). Training scales linearly on CPU.
- **TFT** defaults (32 hidden, 15 epochs, encoder=24) train in ~30 s on 2 k rows; on the full 6-month warehouse it takes a few minutes.
- Calibration values (`reserve_capacity_factor`, `degradation_cost_per_mwh`) are placeholders and should be re-fit against real FIR/SIR clearing data and battery warranty curves before any live use.
- The system is designed to **recommend**, not to auto-bid. Every decision carries a confidence score and reason codes so a human operator can audit it.
