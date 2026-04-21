# Operations Runbook

## Purpose
Operational guidance for running the battery dispatch decision support system.

## Daily workflow
1. Refresh raw data feeds
2. Rebuild inference mart
3. Run forecast batch
4. Generate dispatch recommendations
5. Review confidence and guardrail flags
6. Publish recommendation package
7. Archive outputs and metrics

## Guardrails
- If forecast confidence < configured threshold, use fallback policy
- If interval width is extreme, downgrade risk profile
- If data latency exceeds expected threshold, use fallback policy
- If SOC or cycle constraints would be breached, action must be clipped or set to hold

## Retraining triggers
- forecast MAE worsens by configured threshold
- interval coverage falls below floor
- PSI exceeds threshold on critical features
- policy Sharpe or degradation-adjusted PnL materially deteriorates

## Rollback
If challenger underperforms or post-promotion monitoring fails:
1. restore prior champion artifact
2. freeze challenger
3. record incident note
4. re-run last stable batch

## Incident classes
- Data quality incident
- Forecast degradation incident
- Policy guardrail incident
- Latency incident
- Service availability incident
