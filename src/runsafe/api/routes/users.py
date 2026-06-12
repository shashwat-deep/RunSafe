"""User resource routes."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, status

from runsafe.api.deps import CacheDep, DbDep, SettingsDep, UserDep
from runsafe.db.repositories import DailyLogRepository, UserRepository
from runsafe.domain.acwr import CHRONIC_WINDOW_DAYS, compute_acwr
from runsafe.schemas import StatsRead, UserCreate, UserRead

router = APIRouter(prefix="/users", tags=["users"])


@router.post("", response_model=UserRead, status_code=status.HTTP_201_CREATED)
def create_user(payload: UserCreate, db: DbDep) -> UserRead:
    """Register an athlete with their self-reported training baseline."""
    user = UserRepository(db).create(
        age=payload.age,
        foot_morphology=payload.foot_morphology.value,
        medical_history=payload.medical_history,
        average_weekly_mileage=payload.average_weekly_mileage,
    )
    db.commit()
    return UserRead.model_validate(user)


@router.get("/{user_id}", response_model=UserRead)
def get_user(user: UserDep) -> UserRead:
    return UserRead.model_validate(user)


@router.get("/{user_id}/stats", response_model=StatsRead)
def get_user_stats(user: UserDep, db: DbDep, cache: CacheDep, settings: SettingsDep) -> StatsRead:
    """Acute/chronic workload and ACWR, with baseline backfill for new users."""
    cache_key = f"user:{user.id}:stats"
    cached = cache.get(cache_key)
    if cached is not None:
        return StatsRead.model_validate(cached)

    today = datetime.now(UTC).date()
    repo = DailyLogRepository(db)
    loads = repo.daily_load_series(user.id, CHRONIC_WINDOW_DAYS, today=today)
    result = compute_acwr(
        loads,
        user.average_weekly_mileage,
        days_of_history=repo.days_of_history(user.id, today=today),
    )

    stats = StatsRead(
        acute_7day_load=round(result.acute_daily_load * 7, 2),
        chronic_28day_load=round(result.chronic_daily_load * 7, 2),
        current_acwr=round(result.acwr, 2),
        backfill_active=result.backfill_active,
    )
    cache.set(cache_key, stats.model_dump(), settings.cache_ttl_seconds)
    return stats
