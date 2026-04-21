# Architecture

## Goal
Turn a research-oriented arbitrage framework into an operational data science system.

## Main components

1. **Data ingestion**
   - market prices
   - reserve prices
   - load
   - generation
   - weather
   - operational constraints

2. **DuckDB warehouse**
   - raw tables
   - feature mart
   - train/validation/test splits
   - inference view

3. **Forecast layer**
   - quantile forecasts (`p10`, `p50`, `p90`)
   - pluggable interfaces for TFT or another model
   - calibration and feature importance

4. **Policy layer**
   - dispatch recommendation
   - reserve allocation
   - degradation-aware economics
   - dynamic risk selection
   - fallback policy
   - reason codes
   - guardrails

5. **Backtesting and scenario evaluation**
   - base backtest
   - extreme spike windows
   - winter peaks
   - latency stress
   - partial battery availability

6. **Monitoring**
   - forecast metrics
   - policy metrics
   - drift
   - governance artifacts
   - retraining triggers

7. **Serving**
   - FastAPI endpoint for batch / online inference

## Why this architecture is better than a pure research prototype

- safer default behaviour
- interpretable outputs
- repeatable SQL transformations
- easier deployment
- easier retraining and rollback
- more business-realistic objective function
