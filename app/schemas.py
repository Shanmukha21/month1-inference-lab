"""Pydantic request and response models for the inference API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Input for a deterministic CPU inference workload."""

    values: list[float] = Field(
        ...,
        min_length=1,
        max_length=256,
        description="Feature vector used in the workload.",
    )
    iterations: int = Field(
        default=1000,
        ge=1,
        le=500_000,
        description="Number of inner-loop iterations (controls CPU cost).",
    )
    seed: int = Field(
        default=42,
        ge=0,
        description="Seed for deterministic pseudo-random mixing.",
    )


class PredictResponse(BaseModel):
    """Structured prediction result."""

    prediction: float
    label: Literal["positive", "negative", "neutral"]
    iterations: int
    input_dim: int
    execution_time_ms: float
    model_version: str = "cpu-deterministic-v1"


class ErrorResponse(BaseModel):
    """Standard error payload."""

    detail: str


class HealthResponse(BaseModel):
    """Health check payload."""

    status: Literal["ok"]
    service: str
    version: str


class ServiceInfoResponse(BaseModel):
    """Root endpoint service metadata."""

    service: str
    version: str
    description: str
    endpoints: dict[str, str]


class MetricsResponse(BaseModel):
    """Application metrics snapshot."""

    predict_requests_total: int
    predict_errors_total: int
    predict_latency_ms_sum: float
    predict_latency_ms_avg: float
    uptime_seconds: float
