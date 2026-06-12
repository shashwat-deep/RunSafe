"""Data-access layer: every query in the application lives here.

Routes and services never compose SQL themselves; repositories return ORM
entities or plain values and keep query patterns aligned with the indexes
defined in :mod:`runsafe.db.models`.
"""

from __future__ import annotations

import json
from datetime import date, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from runsafe.db.models import DailyLog, Explanation, User


class UserRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def create(
        self,
        *,
        age: int,
        foot_morphology: str,
        medical_history: str,
        average_weekly_mileage: float,
    ) -> User:
        user = User(
            age=age,
            foot_morphology=foot_morphology,
            medical_history=medical_history,
            average_weekly_mileage=average_weekly_mileage,
        )
        self._session.add(user)
        self._session.flush()
        # Path is derived from the generated primary key — the legacy code
        # wrote the same static path for every user, so all users shared
        # one personalized-model file.
        user.n1_model_path = f"n1_weights/user_{user.id}.pt"
        return user

    def get(self, user_id: int) -> User | None:
        return self._session.get(User, user_id)


class DailyLogRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def exists_for_date(self, user_id: int, log_date: date) -> bool:
        stmt = select(DailyLog.id).where(DailyLog.user_id == user_id, DailyLog.log_date == log_date)
        return self._session.execute(stmt).first() is not None

    def create(
        self,
        *,
        user: User,
        log_date: date,
        distance_km: float,
        average_rpe: int,
        max_pain_score: int,
    ) -> DailyLog:
        trailing_week = (
            self.window_distance(user.id, log_date - timedelta(days=6), log_date) + distance_km
        )
        previous_week = self.window_distance(
            user.id, log_date - timedelta(days=13), log_date - timedelta(days=7)
        )
        spike_pct: float | None = None
        if previous_week > 0:
            spike_pct = (trailing_week - previous_week) / previous_week * 100.0

        log = DailyLog(
            user_id=user.id,
            log_date=log_date,
            distance_km=distance_km,
            average_rpe=average_rpe,
            max_pain_score=max_pain_score,
            trailing_week_km=trailing_week,
            previous_week_km=previous_week if previous_week > 0 else None,
            mileage_spike_pct=spike_pct,
        )
        self._session.add(log)
        self._session.flush()
        return log

    def window_distance(self, user_id: int, start: date, end: date) -> float:
        """Total distance over [start, end] inclusive."""
        stmt = select(func.coalesce(func.sum(DailyLog.distance_km), 0.0)).where(
            DailyLog.user_id == user_id,
            DailyLog.log_date >= start,
            DailyLog.log_date <= end,
        )
        return float(self._session.execute(stmt).scalar_one())

    def count_for_user(self, user_id: int) -> int:
        stmt = select(func.count(DailyLog.id)).where(DailyLog.user_id == user_id)
        return int(self._session.execute(stmt).scalar_one())

    def recent(self, user_id: int, days: int, *, today: date) -> list[DailyLog]:
        """Logs from the trailing ``days``-day window, oldest first."""
        start = today - timedelta(days=days - 1)
        stmt = (
            select(DailyLog)
            .where(DailyLog.user_id == user_id, DailyLog.log_date >= start)
            .order_by(DailyLog.log_date.asc())
        )
        return list(self._session.execute(stmt).scalars())

    def list_page(self, user_id: int, *, offset: int, limit: int) -> tuple[list[DailyLog], int]:
        total = self.count_for_user(user_id)
        stmt = (
            select(DailyLog)
            .where(DailyLog.user_id == user_id)
            .order_by(DailyLog.log_date.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self._session.execute(stmt).scalars()), total

    def daily_load_series(self, user_id: int, days: int, *, today: date) -> list[float]:
        """Per-day distances for the trailing window, zero-filled for rest days."""
        logs = self.recent(user_id, days, today=today)
        by_date = {log.log_date: log.distance_km for log in logs}
        start = today - timedelta(days=days - 1)
        return [by_date.get(start + timedelta(days=i), 0.0) for i in range(days)]

    def days_of_history(self, user_id: int, *, today: date) -> int:
        """Days since the athlete's first log (inclusive); 0 when none exist.

        Distinguishes a genuinely new athlete from rest-day zero-padding in
        fixed-width load series — the ACWR baseline backfill depends on it.
        """
        first = self._session.execute(
            select(func.min(DailyLog.log_date)).where(DailyLog.user_id == user_id)
        ).scalar_one_or_none()
        if first is None:
            return 0
        return (today - first).days + 1


class ExplanationRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def create(
        self,
        *,
        user_id: int,
        risk_level: str,
        overridden: bool,
        dominant_feature: str,
        shap_values: dict[str, float] | None,
    ) -> Explanation:
        explanation = Explanation(
            user_id=user_id,
            risk_level=risk_level,
            overridden=overridden,
            dominant_feature=dominant_feature,
            shap_values_json=json.dumps(shap_values) if shap_values is not None else None,
        )
        self._session.add(explanation)
        self._session.flush()
        return explanation

    def list_page(self, user_id: int, *, offset: int, limit: int) -> tuple[list[Explanation], int]:
        total = int(
            self._session.execute(
                select(func.count(Explanation.id)).where(Explanation.user_id == user_id)
            ).scalar_one()
        )
        stmt = (
            select(Explanation)
            .where(Explanation.user_id == user_id)
            .order_by(Explanation.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self._session.execute(stmt).scalars()), total
