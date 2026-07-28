import argparse
from pathlib import Path

import duckdb

from dispatchflow.constants import DEFAULT_DATABASE


def build_feature_store(
    raw_dir: Path = Path("data/raw"), database: Path = DEFAULT_DATABASE
) -> dict[str, int | str]:
    files = list(raw_dir.glob("yellow_tripdata_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No TLC Parquet files found under {raw_dir}")
    database.parent.mkdir(parents=True, exist_ok=True)
    glob = (raw_dir / "yellow_tripdata_*.parquet").as_posix().replace("'", "''")
    connection = duckdb.connect(str(database))
    connection.execute("DROP TABLE IF EXISTS trips")
    connection.execute(
        f"""
        CREATE TABLE trips AS
        SELECT
            row_number() OVER () AS trip_id,
            tpep_pickup_datetime AS pickup_at,
            tpep_dropoff_datetime AS dropoff_at,
            CAST(PULocationID AS SMALLINT) AS pickup_zone,
            CAST(DOLocationID AS SMALLINT) AS dropoff_zone,
            CAST(trip_distance AS FLOAT) AS trip_distance,
            CAST(COALESCE(passenger_count, 1) AS FLOAT) AS passenger_count,
            CAST(date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime)
                 / 60.0 AS FLOAT) AS duration_minutes,
            CAST(hour(tpep_pickup_datetime) AS TINYINT) AS pickup_hour,
            CAST(dayofweek(tpep_pickup_datetime) AS TINYINT) AS pickup_dow,
            CAST(dayofweek(tpep_pickup_datetime) IN (0, 6) AS TINYINT) AS is_weekend,
            CAST(
                (hour(tpep_pickup_datetime) BETWEEN 7 AND 9)
                OR (hour(tpep_pickup_datetime) BETWEEN 16 AND 19)
                AS TINYINT
            ) AS is_rush_hour
        FROM read_parquet('{glob}', union_by_name = true)
        WHERE
            tpep_pickup_datetime >= TIMESTAMP '2025-01-01'
            AND tpep_pickup_datetime < TIMESTAMP '2025-07-01'
            AND tpep_dropoff_datetime > tpep_pickup_datetime
            AND date_diff('minute', tpep_pickup_datetime, tpep_dropoff_datetime)
                BETWEEN 1 AND 180
            AND trip_distance BETWEEN 0.1 AND 100
            AND PULocationID BETWEEN 1 AND 265
            AND DOLocationID BETWEEN 1 AND 265
        """
    )
    connection.execute("CREATE INDEX trip_time_index ON trips(pickup_at)")
    connection.execute("DROP TABLE IF EXISTS demand")
    connection.execute(
        """
        CREATE TABLE demand AS
        WITH bounds AS (
            SELECT
                time_bucket(INTERVAL '15 minutes', MIN(pickup_at)) AS start_at,
                time_bucket(INTERVAL '15 minutes', MAX(pickup_at)) AS end_at
            FROM trips
        ),
        grid AS (
            SELECT zone_id, bucket_at
            FROM range(1, 266) zones(zone_id)
            CROSS JOIN bounds,
            generate_series(start_at, end_at, INTERVAL '15 minutes') series(bucket_at)
        ),
        counts AS (
            SELECT
                pickup_zone AS zone_id,
                time_bucket(INTERVAL '15 minutes', pickup_at) AS bucket_at,
                COUNT(*) AS order_count
            FROM trips
            GROUP BY ALL
        ),
        complete AS (
            SELECT
                g.zone_id,
                g.bucket_at,
                CAST(COALESCE(c.order_count, 0) AS INTEGER) AS order_count
            FROM grid g
            LEFT JOIN counts c USING(zone_id, bucket_at)
        )
        SELECT
            *,
            hour(bucket_at) AS hour,
            dayofweek(bucket_at) AS dow,
            CAST(dayofweek(bucket_at) IN (0, 6) AS INTEGER) AS is_weekend,
            LAG(order_count, 1) OVER zone_window AS demand_lag_15m,
            LAG(order_count, 4) OVER zone_window AS demand_lag_1h,
            LAG(order_count, 96) OVER zone_window AS demand_lag_1d,
            AVG(order_count) OVER (
                PARTITION BY zone_id ORDER BY bucket_at
                ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING
            ) AS demand_mean_1h,
            AVG(order_count) OVER (
                PARTITION BY zone_id ORDER BY bucket_at
                ROWS BETWEEN 96 PRECEDING AND 1 PRECEDING
            ) AS demand_mean_1d
        FROM complete
        WINDOW zone_window AS (PARTITION BY zone_id ORDER BY bucket_at)
        ORDER BY bucket_at, zone_id
        """
    )
    trip_stats = connection.execute(
        """
        SELECT COUNT(*) AS trip_count,
               MIN(pickup_at)::VARCHAR AS first_pickup,
               MAX(pickup_at)::VARCHAR AS last_pickup
        FROM trips
        """
    ).fetchone()
    demand_rows = connection.execute("SELECT COUNT(*) FROM demand").fetchone()[0]
    connection.close()
    return {
        "trips": trip_stats[0],
        "demand_rows": demand_rows,
        "first_pickup": trip_stats[1],
        "last_pickup": trip_stats[2],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build point-in-time marketplace features.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    args = parser.parse_args()
    print(build_feature_store(args.raw_dir, args.database))


if __name__ == "__main__":
    main()
