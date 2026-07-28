from pathlib import Path

TLC_BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"
DEFAULT_MONTHS = tuple(f"2025-{month:02d}" for month in range(1, 7))
TRAIN_END = "2025-05-01"
VALIDATION_END = "2025-06-01"
TEST_END = "2025-07-01"
DEFAULT_DATABASE = Path("data/marketplace.duckdb")

ETA_RAW_FEATURES = [
    "pickup_zone",
    "dropoff_zone",
    "trip_distance",
    "passenger_count",
    "pickup_hour",
    "pickup_dow",
    "is_weekend",
    "is_rush_hour",
]
