import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from dispatchflow.artifacts import DemandBundle, EtaBundle, EtaFeatureEncoder


def eta_frame():
    return pd.DataFrame(
        {
            "pickup_zone": [1, 1, 2, 2],
            "dropoff_zone": [2, 3, 1, 3],
            "trip_distance": [2.0, 4.0, 2.5, 5.0],
            "passenger_count": [1, 1, 2, 1],
            "pickup_hour": [8, 9, 17, 18],
            "pickup_dow": [1, 1, 2, 2],
            "is_weekend": [0, 0, 0, 0],
            "is_rush_hour": [1, 1, 1, 1],
            "duration_minutes": [10.0, 20.0, 12.0, 25.0],
        }
    )


def test_eta_encoder_uses_training_only_route_statistics():
    frame = eta_frame()
    encoder = EtaFeatureEncoder().fit(frame)
    transformed = encoder.transform(frame)
    assert transformed.loc[0, "route_median_minutes"] == 10
    assert encoder.pickup_minutes(1, 2) == 10
    assert np.isfinite(transformed.to_numpy()).all()


def test_bundle_round_trips(tmp_path):
    frame = eta_frame()
    encoder = EtaFeatureEncoder().fit(frame)
    model = DummyRegressor(strategy="mean").fit(encoder.transform(frame), frame["duration_minutes"])
    bundle = EtaBundle(encoder, model, "v1", {"mae": 1.0})
    path = tmp_path / "eta.joblib"
    bundle.save(path)
    assert EtaBundle.load(path).predict(frame).shape == (4,)

    demand_frame = pd.DataFrame({"zone_id": [1, 2], "lag": [3, 4]})
    demand_model = DummyRegressor().fit(demand_frame, [2, 4])
    demand = DemandBundle(demand_model, ["zone_id", "lag"], "v1", {"wmape": 1.0})
    demand_path = tmp_path / "demand.joblib"
    demand.save(demand_path)
    assert DemandBundle.load(demand_path).predict(demand_frame).shape == (2,)


def test_unfitted_encoder_and_wrong_artifact_fail(tmp_path):
    with pytest.raises(RuntimeError):
        EtaFeatureEncoder().transform(eta_frame())
    wrong = tmp_path / "wrong.joblib"
    DemandBundle(DummyRegressor(), [], "v1", {}).save(wrong)
    with pytest.raises(TypeError):
        EtaBundle.load(wrong)
