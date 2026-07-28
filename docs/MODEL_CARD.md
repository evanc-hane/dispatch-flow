# Model card

## Intended use

DispatchFlow demonstrates ETA estimation, 15-minute zone demand forecasting,
and constrained dispatch for an on-demand marketplace. It is an offline
portfolio benchmark, not a production transportation or employment system.

## Models

- ETA: LightGBM L1 regressor using trip distance, calendar signals, and
  training-only route/zone duration statistics.
- Demand: LightGBM Poisson regressor using calendar signals plus causal
  15-minute, 1-hour, and 1-day lags and rolling means.
- Dispatch: deterministic minimum-cost assignment. It is an optimizer, not a
  learned model.

Training covers January–April 2025, validation covers May, and final testing
covers June. ETA training is a deterministic 2,000,000-row reservoir sample;
validation and test evaluation use all qualifying rows.

## Held-out performance

| Model | Metric | June 2025 |
| --- | --- | ---: |
| ETA | MAE | 3.6531 min |
| ETA | RMSE | 6.5494 min |
| ETA | p90 absolute error | 8.3102 min |
| Demand | MAE | 1.3464 orders |
| Demand | RMSE | 3.3286 orders |
| Demand | WMAPE | 0.2518 |

The replayed optimizer improves mean pickup-time estimate by 8.51% versus
sequential greedy assignment across 2,500 held-out orders. This is a simulated
decision metric and must not be interpreted as an observed causal lift.

## Limitations and risks

Taxi demand and travel patterns differ from food delivery. Courier locations,
availability, and idle time are simulated. Recorded trip distance is used as a
proxy for a routing service estimate but is not available before the actual trip.
Historical route medians can hide congestion changes and sparse-zone errors.

Before production use, evaluate geographic and temporal slices, calibrate
prediction intervals, replace proxy features with point-in-time routing data,
monitor drift, run shadow and canary deployments, and validate marketplace
effects with controlled online experiments.
