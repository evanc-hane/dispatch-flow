from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EtaRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pickup_zone: int = Field(ge=1, le=265)
    dropoff_zone: int = Field(ge=1, le=265)
    trip_distance: float = Field(gt=0, le=100)
    passenger_count: float = Field(ge=0, le=10, default=1)
    requested_at: datetime


class EtaResponse(BaseModel):
    estimated_minutes: float
    model_version: str


class DemandRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    zone_id: int = Field(ge=1, le=265)
    requested_at: datetime
    demand_lag_15m: float = Field(ge=0)
    demand_lag_1h: float = Field(ge=0)
    demand_lag_1d: float = Field(ge=0)
    demand_mean_1h: float = Field(ge=0)
    demand_mean_1d: float = Field(ge=0)


class DemandResponse(BaseModel):
    expected_orders_15m: float
    model_version: str


class Courier(BaseModel):
    courier_id: str = Field(min_length=1, max_length=80)
    current_zone: int = Field(ge=1, le=265)
    idle_minutes: float = Field(ge=0, le=1_440)


class Order(BaseModel):
    order_id: str = Field(min_length=1, max_length=80)
    pickup_zone: int = Field(ge=1, le=265)
    dropoff_zone: int = Field(ge=1, le=265)
    trip_distance: float = Field(gt=0, le=100)
    requested_at: datetime


class DispatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    orders: list[Order] = Field(min_length=1, max_length=100)
    couriers: list[Courier] = Field(min_length=1, max_length=150)

    @model_validator(mode="after")
    def enough_couriers(self):
        if len(self.couriers) < len(self.orders):
            raise ValueError("At least one available courier is required per order")
        if len({item.order_id for item in self.orders}) != len(self.orders):
            raise ValueError("order_id values must be unique")
        if len({item.courier_id for item in self.couriers}) != len(self.couriers):
            raise ValueError("courier_id values must be unique")
        return self


class Match(BaseModel):
    order_id: str
    courier_id: str
    estimated_pickup_minutes: float
    estimated_trip_minutes: float
    idle_minutes: float
    assignment_cost: float


class DispatchResponse(BaseModel):
    matches: list[Match]
    average_pickup_minutes: float
    model_version: str
