"""User schemas with physiological validation bounds."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class FootMorphology(StrEnum):
    NORMAL = "normal"
    FLAT_ARCHED = "flat_arched"
    HIGH_ARCHED = "high_arched"


class UserCreate(BaseModel):
    age: int = Field(ge=13, le=100, description="Athlete age in years")
    foot_morphology: FootMorphology
    medical_history: str = Field(max_length=2000)
    average_weekly_mileage: float = Field(
        ge=0, le=400, description="Self-reported baseline weekly distance (km)"
    )


class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    age: int
    foot_morphology: str
    average_weekly_mileage: float
    created_at: datetime
    # medical_history is intentionally not echoed back in list/read payloads
    # beyond creation context — it is sensitive health data.


class StatsRead(BaseModel):
    acute_7day_load: float
    chronic_28day_load: float
    current_acwr: float
    backfill_active: bool = Field(
        description="True while the chronic load is still blended with the stated baseline"
    )
