import argparse
import json
from datetime import UTC
from pathlib import Path

import duckdb
import numpy as np

from dispatchflow.artifacts import EtaBundle
from dispatchflow.constants import DEFAULT_DATABASE
from dispatchflow.dispatch import DispatchOptimizer
from dispatchflow.schemas import Courier, Order


def replay_marketplace(
    database: Path,
    eta_artifact: Path,
    batches: int = 100,
    batch_size: int = 25,
    seed: int = 42,
) -> dict[str, float | int | str]:
    connection = duckdb.connect(str(database), read_only=True)
    requested_rows = int(batches * batch_size)
    frame = connection.execute(
        f"""
        SELECT * FROM (
        SELECT trip_id, pickup_at, pickup_zone, dropoff_zone, trip_distance
        FROM trips
        WHERE pickup_at >= TIMESTAMP '2025-06-01'
          AND pickup_at < TIMESTAMP '2025-07-01'
        ) USING SAMPLE {requested_rows} ROWS (reservoir, {int(seed)})
        """,
    ).fetchdf()
    supply_zones = connection.execute(
        """
        SELECT * FROM (
        SELECT dropoff_zone FROM trips
        WHERE pickup_at >= TIMESTAMP '2025-05-01'
          AND pickup_at < TIMESTAMP '2025-06-01'
        ) USING SAMPLE 100000 ROWS (reservoir, 42)
        """
    ).fetchnumpy()["dropoff_zone"]
    connection.close()

    rng = np.random.default_rng(seed)
    optimizer = DispatchOptimizer(EtaBundle.load(eta_artifact))
    optimized_pickup = []
    greedy_pickup = []
    optimized_cost = []
    greedy_cost = []
    for batch_index in range(batches):
        selected = frame.iloc[batch_index * batch_size : (batch_index + 1) * batch_size]
        orders = [
            Order(
                order_id=f"order_{row.trip_id}",
                pickup_zone=row.pickup_zone,
                dropoff_zone=row.dropoff_zone,
                trip_distance=row.trip_distance,
                requested_at=row.pickup_at.replace(tzinfo=UTC),
            )
            for row in selected.itertuples()
        ]
        couriers = [
            Courier(
                courier_id=f"courier_{batch_index}_{index}",
                current_zone=int(rng.choice(supply_zones)),
                idle_minutes=float(rng.exponential(18)),
            )
            for index in range(batch_size + max(3, batch_size // 5))
        ]
        optimized = optimizer.optimize(orders, couriers)
        greedy = optimizer.greedy(orders, couriers)
        optimized_pickup.append(optimized.average_pickup_minutes)
        greedy_pickup.append(greedy.average_pickup_minutes)
        optimized_cost.append(optimized.total_cost)
        greedy_cost.append(greedy.total_cost)

    optimized_mean = float(np.mean(optimized_pickup))
    greedy_mean = float(np.mean(greedy_pickup))
    return {
        "batches": batches,
        "orders": batches * batch_size,
        "supply_source": "May 2025 empirical dropoff-zone distribution",
        "order_source": "June 2025 held-out trips",
        "optimized_average_pickup_minutes": round(optimized_mean, 4),
        "greedy_average_pickup_minutes": round(greedy_mean, 4),
        "pickup_eta_improvement": round((greedy_mean - optimized_mean) / max(greedy_mean, 1e-9), 4),
        "optimized_average_cost": round(float(np.mean(optimized_cost)), 4),
        "greedy_average_cost": round(float(np.mean(greedy_cost)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay held-out marketplace batches.")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--eta-artifact", type=Path, default=Path("artifacts/eta.joblib"))
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--output", type=Path, default=Path("reports/replay.json"))
    args = parser.parse_args()
    report = replay_marketplace(
        args.database,
        args.eta_artifact,
        args.batches,
        args.batch_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
