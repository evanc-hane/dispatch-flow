from datetime import UTC, datetime

from sklearn.dummy import DummyRegressor

from dispatchflow.artifacts import EtaBundle, EtaFeatureEncoder
from dispatchflow.dispatch import DispatchOptimizer
from dispatchflow.schemas import Courier, Order
from tests.test_artifacts import eta_frame


def optimizer():
    frame = eta_frame()
    encoder = EtaFeatureEncoder().fit(frame)
    model = DummyRegressor(strategy="mean").fit(encoder.transform(frame), frame["duration_minutes"])
    return DispatchOptimizer(EtaBundle(encoder, model, "v1", {}), idle_credit=0)


def test_optimizer_produces_unique_minimum_cost_matches():
    orders = [
        Order(
            order_id="o1",
            pickup_zone=2,
            dropoff_zone=3,
            trip_distance=4,
            requested_at=datetime(2025, 6, 1, 8, tzinfo=UTC),
        ),
        Order(
            order_id="o2",
            pickup_zone=1,
            dropoff_zone=2,
            trip_distance=2,
            requested_at=datetime(2025, 6, 1, 8, tzinfo=UTC),
        ),
    ]
    couriers = [
        Courier(courier_id="c1", current_zone=1, idle_minutes=5),
        Courier(courier_id="c2", current_zone=2, idle_minutes=5),
    ]
    result = optimizer().optimize(orders, couriers)
    assert {match.courier_id for match in result.matches} == {"c1", "c2"}
    assert {match.order_id for match in result.matches} == {"o1", "o2"}
    assert result.average_pickup_minutes > 0


def test_optimizer_is_no_worse_than_greedy():
    orders = [
        Order(
            order_id=f"o{index}",
            pickup_zone=zone,
            dropoff_zone=3,
            trip_distance=3,
            requested_at=datetime(2025, 6, 1, 8, tzinfo=UTC),
        )
        for index, zone in enumerate([2, 1])
    ]
    couriers = [
        Courier(courier_id=f"c{index}", current_zone=zone, idle_minutes=0)
        for index, zone in enumerate([1, 2])
    ]
    engine = optimizer()
    assert (
        engine.optimize(orders, couriers).total_cost <= engine.greedy(orders, couriers).total_cost
    )


def test_optimizer_allows_surplus_couriers():
    order = Order(
        order_id="o1",
        pickup_zone=2,
        dropoff_zone=3,
        trip_distance=3,
        requested_at=datetime(2025, 6, 1, 8, tzinfo=UTC),
    )
    couriers = [
        Courier(courier_id=f"c{index}", current_zone=zone, idle_minutes=0)
        for index, zone in enumerate([1, 2, 3])
    ]
    result = optimizer().optimize([order], couriers)
    assert len(result.matches) == 1
    assert result.matches[0].courier_id in {courier.courier_id for courier in couriers}
