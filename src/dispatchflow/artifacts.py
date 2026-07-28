from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


@dataclass
class EtaFeatureEncoder:
    global_duration: float = 15.0
    route_duration: dict[tuple[int, int], float] | None = None
    pickup_duration: dict[int, float] | None = None
    dropoff_duration: dict[int, float] | None = None

    def fit(self, frame: pd.DataFrame) -> "EtaFeatureEncoder":
        self.global_duration = float(frame["duration_minutes"].median())
        self.route_duration = (
            frame.groupby(["pickup_zone", "dropoff_zone"])["duration_minutes"].median().to_dict()
        )
        self.pickup_duration = frame.groupby("pickup_zone")["duration_minutes"].median().to_dict()
        self.dropoff_duration = frame.groupby("dropoff_zone")["duration_minutes"].median().to_dict()
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.route_duration is None or self.pickup_duration is None:
            raise RuntimeError("Encoder is not fitted")
        result = pd.DataFrame(index=frame.index)
        result["trip_distance"] = frame["trip_distance"].astype(float)
        result["passenger_count"] = frame["passenger_count"].fillna(1).astype(float)
        hour = frame["pickup_hour"].astype(float)
        dow = frame["pickup_dow"].astype(float)
        result["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        result["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        result["dow_sin"] = np.sin(2 * np.pi * dow / 7)
        result["dow_cos"] = np.cos(2 * np.pi * dow / 7)
        result["is_weekend"] = frame["is_weekend"].astype(float)
        result["is_rush_hour"] = frame["is_rush_hour"].astype(float)
        routes = zip(frame["pickup_zone"], frame["dropoff_zone"], strict=True)
        result["route_median_minutes"] = [
            self.route_duration.get((int(pickup), int(dropoff)), self.global_duration)
            for pickup, dropoff in routes
        ]
        result["pickup_median_minutes"] = (
            frame["pickup_zone"].map(self.pickup_duration).fillna(self.global_duration)
        )
        result["dropoff_median_minutes"] = (
            frame["dropoff_zone"].map(self.dropoff_duration or {}).fillna(self.global_duration)
        )
        return result

    def pickup_minutes(self, courier_zone: int, pickup_zone: int) -> float:
        if self.route_duration is None:
            raise RuntimeError("Encoder is not fitted")
        return float(
            self.route_duration.get(
                (courier_zone, pickup_zone),
                (self.pickup_duration or {}).get(courier_zone, self.global_duration),
            )
        )


@dataclass
class EtaBundle:
    encoder: EtaFeatureEncoder
    model: Any
    version: str
    metrics: dict[str, float]

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.maximum(self.model.predict(self.encoder.transform(frame)), 1.0)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "EtaBundle":
        value = joblib.load(path)
        if not isinstance(value, cls):
            raise TypeError("Artifact is not an EtaBundle")
        return value


@dataclass
class DemandBundle:
    model: Any
    columns: list[str]
    version: str
    metrics: dict[str, float]

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.maximum(self.model.predict(frame[self.columns]), 0)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "DemandBundle":
        value = joblib.load(path)
        if not isinstance(value, cls):
            raise TypeError("Artifact is not a DemandBundle")
        return value
