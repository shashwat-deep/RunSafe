"""Synthetic data generation for bootstrapping the foundational model.

Extracted from the legacy ``database.py`` (which mixed schema, engine setup,
and data generation in one import-side-effect module) and adapted to the
daily-distance schema: each log is a day's run, and weekly aggregates are
derived exactly as the API derives them.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
from loguru import logger
from sqlalchemy.orm import Session

from runsafe.db.models import DailyLog, User
from runsafe.domain.risk import RiskLevel

FOOT_MORPHOLOGIES = {"normal": 0.4, "flat_arched": 0.3, "high_arched": 0.3}
MEDICAL_CONDITIONS = (
    "No significant health issues",
    "History of knee problems",
    "Hip issues",
    "Back pain",
    "Flat feet",
)


def _label_risk(spike_pct: float | None, pain: int, rpe: int, age: int) -> RiskLevel:
    """Heuristic ground-truth labelling for synthetic athletes."""
    risk_score = 0.0
    if spike_pct is not None and spike_pct > 15:
        risk_score += 1.5
    if pain >= 3:
        risk_score += 2.0
    if rpe >= 8:
        risk_score += 1.0
    if age > 45:
        risk_score += 0.5

    if risk_score < 1.5:
        return RiskLevel.LOW
    if risk_score < 3.5:
        return RiskLevel.MEDIUM
    return RiskLevel.HIGH


def generate_synthetic_data(
    session: Session,
    *,
    n_users: int = 1000,
    max_days_per_user: int = 52,
    end_date: date | None = None,
    seed: int | None = 42,
) -> tuple[int, int]:
    """Populate the database with synthetic users and labelled daily logs.

    Returns (n_users_created, n_logs_created). Existing rows are removed —
    synthetic data is a training bootstrap, not something to mix with real
    athletes.
    """
    rng = np.random.default_rng(seed)
    end_date = end_date or date.today()  # noqa: DTZ011 - date-only domain, local is fine

    session.query(DailyLog).delete()
    session.query(User).delete()
    session.flush()

    n_logs = 0
    for _ in range(n_users):
        age = int(rng.integers(18, 66))
        foot = str(rng.choice(list(FOOT_MORPHOLOGIES.keys()), p=list(FOOT_MORPHOLOGIES.values())))
        medical = (
            "No significant health issues"
            if rng.random() < 0.7
            else str(rng.choice(MEDICAL_CONDITIONS))
        )
        baseline_weekly = float(max(5.0, rng.normal(max(0.0, 30 - age * 0.2), 5)))

        user = User(
            age=age,
            foot_morphology=foot,
            medical_history=medical,
            average_weekly_mileage=baseline_weekly,
        )
        session.add(user)
        session.flush()
        user.n1_model_path = f"n1_weights/user_{user.id}.pt"

        n_days = min(max_days_per_user, int(rng.exponential(scale=20)))
        if n_days < 5:
            continue

        day_offsets = sorted(rng.choice(365, size=n_days, replace=False).tolist(), reverse=True)
        daily_by_date: dict[date, float] = {}

        for offset in day_offsets:
            log_date = end_date - timedelta(days=int(offset))
            distance = float(max(0.0, rng.normal(baseline_weekly / 4.5, 2.5)))
            daily_by_date[log_date] = distance

            trailing_week = sum(
                daily_by_date.get(log_date - timedelta(days=i), 0.0) for i in range(7)
            )
            previous_week = sum(
                daily_by_date.get(log_date - timedelta(days=i), 0.0) for i in range(7, 14)
            )
            spike_pct = (
                (trailing_week - previous_week) / previous_week * 100.0
                if previous_week > 0
                else None
            )

            rpe = int(max(2, min(10, round(5 + trailing_week / 30 * 2 + age / 40))))
            pain = int(max(0, min(5, round(rng.exponential(scale=1) / 2))))

            session.add(
                DailyLog(
                    user_id=user.id,
                    log_date=log_date,
                    distance_km=distance,
                    average_rpe=rpe,
                    max_pain_score=pain,
                    trailing_week_km=trailing_week,
                    previous_week_km=previous_week if previous_week > 0 else None,
                    mileage_spike_pct=spike_pct,
                    injury_risk_level=str(_label_risk(spike_pct, pain, rpe, age)),
                )
            )
            n_logs += 1

    session.commit()
    logger.bind(users=n_users, logs=n_logs).info("Synthetic dataset generated")
    return n_users, n_logs
