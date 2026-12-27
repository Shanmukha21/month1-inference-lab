"""FastAPI inference service entrypoint."""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app import __version__
from app.inference import run_inference
from app.metrics import metrics_store
from app.schemas import (
    HealthResponse,
    MetricsResponse,
    PredictRequest,
    PredictResponse,
    ServiceInfoResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Month 1 Inference Lab",
    version=__version__,
    description=(
        "Foundational CPU inference API for AI infrastructure learning "
        "(not a production-grade inference engine)."
    ),
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    if request.url.path.rstrip("/") == "/predict":
        metrics_store.record_predict_error()
    # Drop the echoed input: it can hold NaN/inf, which JSON cannot represent, and
    # encoding it would turn a client error into a 500.
    detail = [
        {"type": err["type"], "loc": list(err["loc"]), "msg": err["msg"]}
        for err in exc.errors()
    ]
    logger.warning("Validation error on %s: %s", request.url.path, detail)
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok", service="month1-inference-lab", version=__version__
    )


@app.get("/", response_model=ServiceInfoResponse)
def root() -> ServiceInfoResponse:
    return ServiceInfoResponse(
        service="month1-inference-lab",
        version=__version__,
        description="Deterministic CPU inference lab service.",
        endpoints={
            "health": "GET /health",
            "predict": "POST /predict",
            "metrics": "GET /metrics",
        },
    )


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest) -> PredictResponse:
    try:
        result = run_inference(
            body.values,
            iterations=body.iterations,
            seed=body.seed,
        )
    except ValueError as exc:
        metrics_store.record_predict_error()
        logger.exception("Inference failed")
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    metrics_store.record_predict_success(result.execution_time_ms)
    return PredictResponse(
        prediction=result.prediction,
        label=result.label,  # type: ignore[arg-type]
        iterations=body.iterations,
        input_dim=len(body.values),
        execution_time_ms=round(result.execution_time_ms, 4),
    )


@app.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    data = metrics_store.snapshot()
    return MetricsResponse(
        predict_requests_total=int(data["predict_requests_total"]),
        predict_errors_total=int(data["predict_errors_total"]),
        predict_latency_ms_sum=round(float(data["predict_latency_ms_sum"]), 4),
        predict_latency_ms_avg=round(float(data["predict_latency_ms_avg"]), 4),
        uptime_seconds=round(float(data["uptime_seconds"]), 2),
    )
