import numpy as np

from dispatchflow.train import demand_metrics, regression_metrics


def test_regression_metrics():
    report = regression_metrics(np.array([10, 20, 30]), np.array([12, 18, 33]))
    assert report["mae"] == 2.3333
    assert report["p90_absolute_error"] == 2.8


def test_demand_metrics():
    report = demand_metrics(np.array([0, 10, 20]), np.array([1, 8, 22]))
    assert report["mae"] == 1.6667
    assert report["wmape"] == 0.1667
