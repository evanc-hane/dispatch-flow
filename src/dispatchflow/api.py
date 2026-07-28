import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from prometheus_client import CollectorRegistry, Counter, Histogram, make_asgi_app

from dispatchflow import __version__
from dispatchflow.artifacts import DemandBundle, EtaBundle
from dispatchflow.dispatch import DispatchOptimizer
from dispatchflow.schemas import (
    DemandRequest,
    DemandResponse,
    DispatchRequest,
    DispatchResponse,
    EtaRequest,
    EtaResponse,
)


def _eta_frame(payload: EtaRequest) -> pd.DataFrame:
    requested = payload.requested_at
    return pd.DataFrame(
        [
            {
                "pickup_zone": payload.pickup_zone,
                "dropoff_zone": payload.dropoff_zone,
                "trip_distance": payload.trip_distance,
                "passenger_count": payload.passenger_count,
                "pickup_hour": requested.hour,
                "pickup_dow": (requested.weekday() + 1) % 7,
                "is_weekend": int(requested.weekday() >= 5),
                "is_rush_hour": int(7 <= requested.hour <= 9 or 16 <= requested.hour <= 19),
            }
        ]
    )


def _demand_frame(payload: DemandRequest) -> pd.DataFrame:
    requested = payload.requested_at
    return pd.DataFrame(
        [
            {
                "zone_id": payload.zone_id,
                "hour": requested.hour,
                "dow": (requested.weekday() + 1) % 7,
                "is_weekend": int(requested.weekday() >= 5),
                "demand_lag_15m": payload.demand_lag_15m,
                "demand_lag_1h": payload.demand_lag_1h,
                "demand_lag_1d": payload.demand_lag_1d,
                "demand_mean_1h": payload.demand_mean_1h,
                "demand_mean_1d": payload.demand_mean_1d,
            }
        ]
    )


def create_app(artifact_dir: Path | str | None = None) -> FastAPI:
    directory = Path(artifact_dir or os.getenv("DISPATCHFLOW_ARTIFACT_DIR", "artifacts"))
    registry = CollectorRegistry()
    requests_total = Counter(
        "dispatchflow_requests_total",
        "Marketplace inference requests.",
        ["endpoint", "status"],
        registry=registry,
    )
    latency = Histogram(
        "dispatchflow_latency_seconds",
        "Marketplace inference latency.",
        ["endpoint"],
        registry=registry,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        eta_path = directory / "eta.joblib"
        demand_path = directory / "demand.joblib"
        app.state.eta = EtaBundle.load(eta_path) if eta_path.exists() else None
        app.state.demand = DemandBundle.load(demand_path) if demand_path.exists() else None
        app.state.optimizer = DispatchOptimizer(app.state.eta) if app.state.eta else None
        yield

    app = FastAPI(
        title="DispatchFlow",
        version=__version__,
        description="Real-time marketplace ETA, demand, and dispatch decisions.",
        lifespan=lifespan,
    )
    app.mount("/metrics", make_asgi_app(registry=registry))

    @app.get("/health")
    def health(request: Request):
        ready = request.app.state.eta is not None and request.app.state.demand is not None
        if not ready:
            raise HTTPException(status_code=503, detail="Model artifacts are unavailable")
        return {"status": "healthy", "model_version": request.app.state.eta.version}

    @app.post("/v1/eta", response_model=EtaResponse)
    def eta(payload: EtaRequest, request: Request):
        started = perf_counter()
        bundle: EtaBundle | None = request.app.state.eta
        if bundle is None:
            requests_total.labels("eta", "unavailable").inc()
            raise HTTPException(status_code=503, detail="ETA model is unavailable")
        estimate = float(bundle.predict(_eta_frame(payload))[0])
        requests_total.labels("eta", "success").inc()
        latency.labels("eta").observe(perf_counter() - started)
        return EtaResponse(estimated_minutes=round(estimate, 3), model_version=bundle.version)

    @app.post("/v1/demand", response_model=DemandResponse)
    def demand(payload: DemandRequest, request: Request):
        started = perf_counter()
        bundle: DemandBundle | None = request.app.state.demand
        if bundle is None:
            requests_total.labels("demand", "unavailable").inc()
            raise HTTPException(status_code=503, detail="Demand model is unavailable")
        estimate = float(bundle.predict(_demand_frame(payload))[0])
        requests_total.labels("demand", "success").inc()
        latency.labels("demand").observe(perf_counter() - started)
        return DemandResponse(expected_orders_15m=round(estimate, 3), model_version=bundle.version)

    @app.post("/v1/dispatch", response_model=DispatchResponse)
    def dispatch(payload: DispatchRequest, request: Request):
        started = perf_counter()
        optimizer: DispatchOptimizer | None = request.app.state.optimizer
        if optimizer is None:
            requests_total.labels("dispatch", "unavailable").inc()
            raise HTTPException(status_code=503, detail="Dispatch optimizer is unavailable")
        result = optimizer.optimize(payload.orders, payload.couriers)
        requests_total.labels("dispatch", "success").inc()
        latency.labels("dispatch").observe(perf_counter() - started)
        return DispatchResponse(
            matches=result.matches,
            average_pickup_minutes=round(result.average_pickup_minutes, 3),
            model_version=optimizer.eta_bundle.version,
        )

    return app


app = create_app()
