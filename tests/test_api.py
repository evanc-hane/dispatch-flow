from datetime import UTC, datetime

import pandas as pd
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor

from dispatchflow.api import create_app
from dispatchflow.artifacts import DemandBundle, EtaBundle, EtaFeatureEncoder
from tests.test_artifacts import eta_frame


def artifact_directory(tmp_path):
    frame = eta_frame()
    encoder = EtaFeatureEncoder().fit(frame)
    eta_model = DummyRegressor(strategy="mean").fit(
        encoder.transform(frame), frame["duration_minutes"]
    )
    EtaBundle(encoder, eta_model, "test-v1", {"mae": 1.0}).save(tmp_path / "eta.joblib")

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
    demand_frame = pd.DataFrame(
        [
            {
                "zone_id": 1,
                "hour": 8,
                "dow": 1,
                "is_weekend": 0,
                "demand_lag_15m": 2,
                "demand_lag_1h": 3,
                "demand_lag_1d": 4,
                "demand_mean_1h": 3,
                "demand_mean_1d": 4,
            }
        ]
    )
    demand_model = DummyRegressor(strategy="constant", constant=3).fit(demand_frame, [3])
    DemandBundle(demand_model, demand_columns, "test-v1", {"wmape": 0.2}).save(
        tmp_path / "demand.joblib"
    )
    return tmp_path


def test_marketplace_endpoints_and_metrics(tmp_path):
    requested_at = datetime(2025, 6, 1, 8, tzinfo=UTC).isoformat()
    with TestClient(create_app(artifact_directory(tmp_path))) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_version"] == "test-v1"

        eta = client.post(
            "/v1/eta",
            json={
                "pickup_zone": 1,
                "dropoff_zone": 2,
                "trip_distance": 3,
                "passenger_count": 1,
                "requested_at": requested_at,
            },
        )
        assert eta.status_code == 200
        assert eta.json()["estimated_minutes"] > 0

        demand = client.post(
            "/v1/demand",
            json={
                "zone_id": 1,
                "requested_at": requested_at,
                "demand_lag_15m": 2,
                "demand_lag_1h": 3,
                "demand_lag_1d": 4,
                "demand_mean_1h": 3,
                "demand_mean_1d": 4,
            },
        )
        assert demand.status_code == 200
        assert demand.json()["expected_orders_15m"] == 3

        dispatch = client.post(
            "/v1/dispatch",
            json={
                "orders": [
                    {
                        "order_id": "o1",
                        "pickup_zone": 2,
                        "dropoff_zone": 3,
                        "trip_distance": 4,
                        "requested_at": requested_at,
                    }
                ],
                "couriers": [
                    {"courier_id": "c1", "current_zone": 1, "idle_minutes": 5},
                    {"courier_id": "c2", "current_zone": 2, "idle_minutes": 2},
                ],
            },
        )
        assert dispatch.status_code == 200
        assert len(dispatch.json()["matches"]) == 1

        metrics = client.get("/metrics/")
        assert metrics.status_code == 200
        assert "dispatchflow_requests_total" in metrics.text


def test_health_reports_missing_artifacts(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        response = client.get("/health")
    assert response.status_code == 503
