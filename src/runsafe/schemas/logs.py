"""Daily training-log schemas.

Breaking change from the legacy API: a log records the day's actual run
(``distance_km``); weekly aggregates are derived server-side. The legacy
contract accepted a self-reported weekly figure and silently never populated
the derived features the ML pipeline trains on.
"""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DailyLogCreate(BaseModel):
    log_date: date | None = Field(default=None, description="Defaults to today (UTC) when omitted")
    distance_km: float = Field(ge=0, le=400)
    average_rpe: int = Field(ge=1, le=10, description="Rating of perceived exertion (Borg CR10)")
    max_pain_score: int = Field(ge=0, le=10)

    @field_validator("log_date")
    @classmethod
    def _not_in_future(cls, value: date | None) -> date | None:
        from datetime import UTC, datetime

        if value is not None and value > datetime.now(UTC).date():
            msg = "log_date cannot be in the future"
            raise ValueError(msg)
        return value


class DailyLogRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    log_date: date
    distance_km: float
    average_rpe: int
    max_pain_score: int
    trailing_week_km: float
    previous_week_km: float | None
    mileage_spike_pct: float | None
