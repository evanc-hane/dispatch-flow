# Architecture

DispatchFlow separates offline feature computation, model training, online
inference, and decision optimization so each component can evolve independently.

## Offline path

1. `dispatchflow-download` retrieves immutable monthly NYC TLC Parquet files.
2. `dispatchflow-features` validates trips and materializes `trips` and `demand`
   tables in DuckDB.
3. `dispatchflow-train` applies chronological splits, fits training-only
   encoders and LightGBM models, then versions both artifacts.
4. `dispatchflow-replay` samples June orders and simulated May-based courier
   supply to compare global assignment with a greedy baseline.

Demand features are computed on a complete zone/time grid. Lag and rolling
windows exclude the current target interval, preventing target leakage.

## Online path

FastAPI loads immutable ETA and demand bundles once during application startup.
Requests are validated by Pydantic and return the artifact version with every
prediction. The dispatch endpoint creates a dense courier-order cost graph and
uses OR-Tools to minimize total pickup cost while applying a configurable
idle-time fairness credit.

Surplus couriers are represented by zero-cost dummy orders to balance the
assignment graph. Dummy matches are discarded before the response.

## Production evolution

A production deployment would replace local DuckDB with an offline warehouse,
join the same feature definitions to an online store, consume courier locations
from a stream, call a routing service for pre-trip distances, and publish
decisions through a low-latency regional service. Model, feature, and routing
versions should be logged together for delayed outcome joins and experiments.

Key service-level indicators are inference latency, assignment latency,
prediction drift, unmatched order rate, pickup lateness, cancellation rate, and
courier utilization. Prometheus instrumentation in this repository establishes
the serving-side measurement seam.
