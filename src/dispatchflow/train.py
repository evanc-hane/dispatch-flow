import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from dispatchflow.artifacts import DemandBundle, EtaBundle, EtaFeatureEncoder
from dispatchflow.constants import DEFAULT_DATABASE


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = np.abs(actual - predicted)
    return {
        "mae": round(float(mean_absolute_error(actual, predicted)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(actual, predicted))), 4),
        "p90_absolute_error": round(float(np.quantile(error, 0.90)), 4),
    }


def demand_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    absolute_error = np.abs(actual - predicted)
    return {
        "mae": round(float(absolute_error.mean()), 4),
        "rmse": round(float(np.sqrt(np.mean((actual - predicted) ** 2))), 4),
        "wmape": round(float(absolute_error.sum() / max(actual.sum(), 1)), 4),
    }


def read_split(
    connection: duckdb.DuckDBPyConnection,
    table: str,
    start: str,
    end: str,
    sample: int | None = None,
):
    time_column = "pickup_at" if table == "trips" else "bucket_at"
    filtered = f"SELECT * FROM {table} WHERE {time_column} >= ? AND {time_column} < ?"
    if sample:
        query = (
            f"SELECT * FROM ({filtered}) "
            f"USING SAMPLE {int(sample)} ROWS (reservoir, 42) ORDER BY {time_column}"
        )
    else:
        query = f"{filtered} ORDER BY {time_column}"
    return connection.execute(query, [start, end]).fetchdf()


def train_pipeline(
    database: Path,
    artifacts: Path,
    report_path: Path,
    max_eta_train_rows: int = 2_000_000,
) -> dict[str, object]:
    connection = duckdb.connect(str(database), read_only=True)
    eta_train = read_split(connection, "trips", "2025-01-01", "2025-05-01", max_eta_train_rows)
    eta_validation = read_split(connection, "trips", "2025-05-01", "2025-06-01")
    eta_test = read_split(connection, "trips", "2025-06-01", "2025-07-01")
    demand_train = read_split(connection, "demand", "2025-01-02", "2025-05-01")
    demand_validation = read_split(connection, "demand", "2025-05-01", "2025-06-01")
    demand_test = read_split(connection, "demand", "2025-06-01", "2025-07-01")
    total_trips = connection.execute("SELECT COUNT(*) FROM trips").fetchone()[0]
    connection.close()

    encoder = EtaFeatureEncoder().fit(eta_train)
    eta_model = LGBMRegressor(
        objective="regression_l1",
        n_estimators=350,
        learning_rate=0.05,
        num_leaves=48,
        min_child_samples=100,
        subsample=0.85,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    eta_model.fit(encoder.transform(eta_train), eta_train["duration_minutes"])
    eta_validation_prediction = np.maximum(eta_model.predict(encoder.transform(eta_validation)), 1)
    eta_test_prediction = np.maximum(eta_model.predict(encoder.transform(eta_test)), 1)
    eta_metrics = regression_metrics(eta_test["duration_minutes"].to_numpy(), eta_test_prediction)

    demand_columns = [
        "zone_id",
        "hour",
        "dow",
        "is_weekend",
        "demand_lag_15m",
        "demand_lag_1h",
        "demand_lag_1d",
        "demand_mean_1h",
        "demand_mean_1d",
    ]
    demand_model = LGBMRegressor(
        objective="poisson",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=40,
        min_child_samples=100,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    demand_model.fit(demand_train[demand_columns], demand_train["order_count"])
    demand_validation_prediction = np.maximum(
        demand_model.predict(demand_validation[demand_columns]), 0
    )
    demand_test_prediction = np.maximum(demand_model.predict(demand_test[demand_columns]), 0)
    demand_test_metrics = demand_metrics(
        demand_test["order_count"].to_numpy(), demand_test_prediction
    )

    version = datetime.now(UTC).strftime("%Y%m%d.%H%M%S")
    eta_bundle = EtaBundle(encoder, eta_model, version, eta_metrics)
    demand_bundle = DemandBundle(demand_model, demand_columns, version, demand_test_metrics)
    eta_bundle.save(artifacts / "eta.joblib")
    demand_bundle.save(artifacts / "demand.joblib")

    report = {
        "version": version,
        "data": {
            "processed_trips": int(total_trips),
            "eta_training_rows": len(eta_train),
            "eta_validation_rows": len(eta_validation),
            "eta_test_rows": len(eta_test),
            "demand_training_rows": len(demand_train),
            "demand_validation_rows": len(demand_validation),
            "demand_test_rows": len(demand_test),
        },
        "validation": {
            "train": "2025-01-01 through 2025-04-30",
            "validation": "2025-05-01 through 2025-05-31",
            "test": "2025-06-01 through 2025-06-30",
            "point_in_time_correct": True,
        },
        "eta": {
            "test_metrics": eta_metrics,
            "validation_metrics": regression_metrics(
                eta_validation["duration_minutes"].to_numpy(),
                eta_validation_prediction,
            ),
            "routing_distance_limitation": (
                "Recorded trip distance is treated as a routing-service estimate; "
                "production training requires point-in-time route estimates."
            ),
        },
        "demand": {
            "test_metrics": demand_test_metrics,
            "validation_metrics": demand_metrics(
                demand_validation["order_count"].to_numpy(),
                demand_validation_prediction,
            ),
        },
        "limitations": [
            "Taxi trips are a proxy for an on-demand delivery marketplace.",
            "Courier supply and dispatch outcomes are simulated, not observed.",
            "The system is an offline benchmark and portfolio project.",
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DispatchFlow marketplace models.")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--report", type=Path, default=Path("reports/evaluation.json"))
    parser.add_argument("--max-eta-train-rows", type=int, default=2_000_000)
    args = parser.parse_args()
    print(
        json.dumps(
            train_pipeline(
                args.database,
                args.artifacts,
                args.report,
                args.max_eta_train_rows,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
