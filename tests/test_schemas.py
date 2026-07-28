from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from dispatchflow.schemas import Courier, DispatchRequest, Order


def test_dispatch_requires_enough_unique_couriers():
    order = Order(
        order_id="o1",
        pickup_zone=1,
        dropoff_zone=2,
        trip_distance=2,
        requested_at=datetime(2025, 1, 1, tzinfo=UTC),
    )
    with pytest.raises(ValidationError):
        DispatchRequest(
            orders=[order, order],
            couriers=[Courier(courier_id="c1", current_zone=1, idle_minutes=0)],
        )
