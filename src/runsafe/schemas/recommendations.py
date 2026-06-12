"""Recommendation and explanation response schemas."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class GuardrailInfo(BaseModel):
    overridden: bool
    rule: str
    acwr: float
    acwr_threshold: float


class ExplanationInfo(BaseModel):
    dominant_feature: str
    message: str
    shap_values: dict[str, float] | None = None


class RecommendationRead(BaseModel):
    risk_level: str
    recommendation: str
    model_source: str = Field(description="'foundational' or 'personalized'")
    probabilities: dict[str, float]
    guardrail: GuardrailInfo
    explanation: ExplanationInfo | None


class ExplanationRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    risk_level: str
    overridden: bool
    dominant_feature: str
    created_at: datetime
