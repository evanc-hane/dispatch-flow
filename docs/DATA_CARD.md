# Data card

## Source

The pipeline downloads January–June 2025 Yellow Taxi trip records published by
the New York City Taxi and Limousine Commission. Monthly files are provided as
Parquet and include pickup/drop-off timestamps and zones, trip distance, and
passenger count.

NYC TLC states that trip records are submitted by technology providers and may
contain inaccuracies. The source page is:
https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

## Processing

Rows are restricted to the six-month study window and must have:

- duration between 1 and 180 minutes;
- distance between 0.1 and 100 miles;
- valid pickup and drop-off location identifiers from 1 through 265.

The resulting `trips` table contains 23,034,798 records. Demand aggregation
creates 4,604,640 zone × 15-minute rows, including zero-demand intervals.

## Splits and leakage controls

- Training: January 1–April 30, 2025
- Validation: May 1–31, 2025
- Test: June 1–30, 2025

All splits are chronological. Route statistics are fitted only on training
records. Demand lags and rolling features are shifted by one interval so the
current target is never included.

## Exclusions

Raw Parquet, DuckDB databases, and model artifacts are excluded from Git because
they are large and reproducible. The repository does not redistribute TLC data.
Courier supply is not present in TLC records and is simulated only for replay.
