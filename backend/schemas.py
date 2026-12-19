"""Pydantic v2 request and response schemas for HollowSpace v2 FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class AnalyzeStarRequest(BaseModel):
    target: str = Field(..., description="Star name, KIC ID, or TIC ID (e.g., 'Kepler-90', 'KIC 11442793', 'TOI-700')")
    mission: Literal["auto", "kepler", "tess"] = "auto"
    mode: Literal["blind", "manual"] = "blind"
    search_method: Literal["bls", "tls"] = "bls"
    period: float | None = Field(default=None, gt=0.05)
    t0: float | None = None
    duration_hours: float | None = Field(default=None, gt=0.1)
    max_segments: int = Field(default=16, ge=1, le=18)


class RefoldRequest(BaseModel):
    cache_key: str
    period: float = Field(..., gt=0.05)
    t0: float
    duration_hours: float = Field(..., gt=0.1)
    optimize_t0: bool = False


class PixelDiagnosticRequest(BaseModel):
    target: str
    mission: Literal["kepler", "tess"] = "kepler"
    period: float = Field(..., gt=0.05)
    t0: float
    duration_hours: float = Field(..., gt=0.1)


class PdfReportRequest(BaseModel):
    target_id: str
    mission: str
    ephemeris: dict[str, float]
    prediction: dict[str, Any]
    views: dict[str, list[float]]
    gradcam: dict[str, list[float]]
    scorecard: list[dict[str, Any]]
