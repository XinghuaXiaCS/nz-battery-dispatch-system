# Model Card

## Model name
NZ Battery Dispatch Decision Support System

## Intended use
Operational recommendation support for battery dispatch and reserve allocation in the New Zealand electricity market.

## Not intended for
Fully automated live market bidding without human review, legal or compliance decisions, or scenarios outside the supported market and battery assumptions.

## Inputs
- historical price features
- calendar features
- load / generation features
- reserve price features
- weather features
- operational state (SOC, availability, recent cycles)

## Outputs
- forecast quantiles
- dispatch action
- reserve allocation
- confidence
- reason codes
- fallback status

## Key assumptions
- configured battery parameters
- quality and timeliness of input data
- degradation cost approximation
- configurable but simplified reserve stacking logic

## Risks
- market regime shift
- data latency or missingness
- forecast miscalibration in stress events
- overreliance on simulated backtests

## Controls
- fallback policy
- guardrails
- drift monitoring
- champion–challenger promotion rules
- human review
