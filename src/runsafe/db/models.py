"""SQLAlchemy 2.0 typed ORM models.

Schema changes from the legacy version:

* ``daily_logs`` records the day's actual run (``distance_km``) and derives
  weekly aggregates server-side. The legacy API accepted a self-reported
  weekly figure and never populated ``previous_week_mileage`` /
  ``mileage_spike_pct``, so every real user's rows were silently dropped by
  the training pipeline's ``dropna``.
* One log per user per day (unique constraint) — duplicates skewed ACWR.
* Composite index on ``(user_id, log_date)`` matching every hot query.
* ``explanations`` persists SHAP snapshots so the explanation-history
  endpoint serves real data instead of hardcoded samples.
* Check constraints enforce physiological ranges at the storage layer.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

from sqlalchemy import (
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint("age >= 13 AND age <= 100", name="ck_users_age_range"),
        CheckConstraint(
            "average_weekly_mileage >= 0 AND average_weekly_mileage <= 400",
            name="ck_users_baseline_range",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    age: Mapped[int] = mapped_column(Integer)
    foot_morphology: Mapped[str] = mapped_column(String(50))
    medical_history: Mapped[str] = mapped_column(Text)
    average_weekly_mileage: Mapped[float] = mapped_column(Float)
    n1_model_path: Mapped[str | None] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    daily_logs: Mapped[list[DailyLog]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    explanations: Mapped[list[Explanation]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class DailyLog(Base):
    __tablename__ = "daily_logs"
    __table_args__ = (
        UniqueConstraint("user_id", "log_date", name="uq_daily_logs_user_date"),
        Index("ix_daily_logs_user_date", "user_id", "log_date"),
        CheckConstraint("distance_km >= 0 AND distance_km <= 400", name="ck_logs_distance"),
        CheckConstraint("average_rpe >= 1 AND average_rpe <= 10", name="ck_logs_rpe"),
        CheckConstraint("max_pain_score >= 0 AND max_pain_score <= 10", name="ck_logs_pain"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    log_date: Mapped[date] = mapped_column(Date)

    # Logged by the athlete
    distance_km: Mapped[float] = mapped_column(Float)
    average_rpe: Mapped[int] = mapped_column(Integer)
    max_pain_score: Mapped[int] = mapped_column(Integer)

    # Derived server-side at write time (trailing 7-day windows)
    trailing_week_km: Mapped[float] = mapped_column(Float)
    previous_week_km: Mapped[float | None] = mapped_column(Float)
    mileage_spike_pct: Mapped[float | None] = mapped_column(Float)

    # Ground-truth label; populated for synthetic/labelled data only
    injury_risk_level: Mapped[str | None] = mapped_column(String(20))

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    user: Mapped[User] = relationship(back_populates="daily_logs")


class Explanation(Base):
    __tablename__ = "explanations"
    __table_args__ = (Index("ix_explanations_user_created", "user_id", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    risk_level: Mapped[str] = mapped_column(String(20))
    overridden: Mapped[bool] = mapped_column(default=False)
    dominant_feature: Mapped[str] = mapped_column(String(100))
    shap_values_json: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    user: Mapped[User] = relationship(back_populates="explanations")
