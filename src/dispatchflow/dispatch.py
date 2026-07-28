from dataclasses import dataclass

import numpy as np
import pandas as pd
from ortools.graph.python import linear_sum_assignment

from dispatchflow.artifacts import EtaBundle
from dispatchflow.schemas import Courier, Match, Order


@dataclass
class AssignmentResult:
    matches: list[Match]

    @property
    def average_pickup_minutes(self) -> float:
        return float(np.mean([item.estimated_pickup_minutes for item in self.matches]))

    @property
    def total_cost(self) -> float:
        return float(sum(item.assignment_cost for item in self.matches))


class DispatchOptimizer:
    """One-to-one minimum-cost assignment with an idle-time fairness credit."""

    def __init__(self, eta_bundle: EtaBundle, idle_credit: float = 0.04) -> None:
        self.eta_bundle = eta_bundle
        self.idle_credit = idle_credit

    def _cost(self, courier: Courier, order: Order) -> tuple[float, float]:
        pickup_minutes = self.eta_bundle.encoder.pickup_minutes(
            courier.current_zone, order.pickup_zone
        )
        cost = max(pickup_minutes - self.idle_credit * courier.idle_minutes, 0.01)
        return cost, pickup_minutes

    def _match(self, courier: Courier, order: Order, cost: float, pickup: float) -> Match:
        requested = order.requested_at
        frame = pd.DataFrame(
            [
                {
                    "pickup_zone": order.pickup_zone,
                    "dropoff_zone": order.dropoff_zone,
                    "trip_distance": order.trip_distance,
                    "passenger_count": 1,
                    "pickup_hour": requested.hour,
                    "pickup_dow": (requested.weekday() + 1) % 7,
                    "is_weekend": int(requested.weekday() >= 5),
                    "is_rush_hour": int(7 <= requested.hour <= 9 or 16 <= requested.hour <= 19),
                }
            ]
        )
        trip_eta = float(self.eta_bundle.predict(frame)[0])
        return Match(
            order_id=order.order_id,
            courier_id=courier.courier_id,
            estimated_pickup_minutes=round(pickup, 3),
            estimated_trip_minutes=round(trip_eta, 3),
            idle_minutes=courier.idle_minutes,
            assignment_cost=round(cost, 3),
        )

    def optimize(self, orders: list[Order], couriers: list[Courier]) -> AssignmentResult:
        if len(couriers) < len(orders):
            raise ValueError("At least one courier is required for every order.")
        solver = linear_sum_assignment.SimpleLinearSumAssignment()
        lookup = {}
        for order_index, order in enumerate(orders):
            for courier_index, courier in enumerate(couriers):
                cost, pickup = self._cost(courier, order)
                solver.add_arc_with_cost(order_index, courier_index, int(round(cost * 1_000)))
                lookup[(order_index, courier_index)] = (cost, pickup)
        # This OR-Tools solver expects a balanced graph. Dummy orders allow surplus
        # couriers to remain idle without changing the objective for real orders.
        for dummy_order_index in range(len(orders), len(couriers)):
            for courier_index in range(len(couriers)):
                solver.add_arc_with_cost(dummy_order_index, courier_index, 0)
        status = solver.solve()
        if status != solver.OPTIMAL:
            raise RuntimeError(f"Assignment solver failed with status {status}")
        matches = []
        for order_index, order in enumerate(orders):
            courier_index = solver.right_mate(order_index)
            courier = couriers[courier_index]
            cost, pickup = lookup[(order_index, courier_index)]
            matches.append(self._match(courier, order, cost, pickup))
        return AssignmentResult(matches)

    def greedy(self, orders: list[Order], couriers: list[Courier]) -> AssignmentResult:
        available = list(couriers)
        matches = []
        for order in orders:
            choices = [(self._cost(courier, order), courier) for courier in available]
            (cost, pickup), courier = min(choices, key=lambda item: item[0][0])
            available.remove(courier)
            matches.append(self._match(courier, order, cost, pickup))
        return AssignmentResult(matches)
