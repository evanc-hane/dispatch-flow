from datetime import datetime

import duckdb
import pandas as pd

from dispatchflow.features import build_feature_store


def test_feature_store_builds_causal_demand_lags(tmp_path):
    rows = []
    for month in range(1, 7):
        for index in range(8):
            pickup = datetime(2025, month, 2, 8, index * 2)
            rows.append(
                {
                    "tpep_pickup_datetime": pickup,
                    "tpep_dropoff_datetime": pickup + pd.Timedelta(minutes=10 + index),
                    "PULocationID": 10,
                    "DOLocationID": 20,
                    "trip_distance": 2 + index / 10,
                    "passenger_count": 1,
                }
            )
    raw = tmp_path / "raw"
    raw.mkdir()
    connection = duckdb.connect()
    connection.register("fixture", pd.DataFrame(rows))
    connection.execute(
        f"COPY fixture TO '{(raw / 'yellow_tripdata_fixture.parquet').as_posix()}' (FORMAT PARQUET)"
    )
    connection.close()

    database = tmp_path / "marketplace.duckdb"
    stats = build_feature_store(raw, database)
    assert stats["trips"] == len(rows)
    connection = duckdb.connect(str(database), read_only=True)
    demand = connection.execute(
        """
        SELECT order_count, demand_lag_15m
        FROM demand WHERE zone_id = 10 ORDER BY bucket_at LIMIT 2
        """
    ).fetchall()
    connection.close()
    assert demand[0][1] is None
    assert demand[1][1] == demand[0][0]
