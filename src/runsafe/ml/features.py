"""Feature schema shared by training and serving.

Train/serve skew was a core legacy defect: the API never built features at
all (predictions were hardcoded). Every component now derives its feature
frame from the definitions in this module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from runsafe.db.models import DailyLog, User

NUMERIC_FEATURES: tuple[str, ...] = (
    "age",
    "average_weekly_mileage",
    "previous_week_km",
    "trailing_week_km",
    "mileage_spike_pct",
    "average_rpe",
    "max_pain_score",
)

CATEGORICAL_FEATURES: tuple[str, ...] = ("foot_morphology", "medical_history")

ALL_FEATURES: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET_COLUMN = "injury_risk_level"

#: Inputs to the personalized (N=1) model: the numeric features plus the
#: foundational model's class probabilities, in canonical class order.
N1_FEATURE_NAMES: tuple[str, ...] = (*NUMERIC_FEATURES, "prob_low", "prob_medium", "prob_high")

#: i18n display keys per feature (used by explanations).
FEATURE_DISPLAY_KEYS: dict[str, str] = {name: f"feature.{name}" for name in N1_FEATURE_NAMES}


def build_inference_frame(user: User, latest_log: DailyLog) -> pd.DataFrame:
    """Single-row feature frame for the foundational model."""
    return pd.DataFrame(
        [
            {
                "age": user.age,
                "average_weekly_mileage": user.average_weekly_mileage,
                "previous_week_km": (
                    latest_log.previous_week_km
                    if latest_log.previous_week_km is not None
                    else user.average_weekly_mileage
                ),
                "trailing_week_km": latest_log.trailing_week_km,
                "mileage_spike_pct": (
                    latest_log.mileage_spike_pct
                    if latest_log.mileage_spike_pct is not None
                    else 0.0
                ),
                "average_rpe": latest_log.average_rpe,
                "max_pain_score": latest_log.max_pain_score,
                "foot_morphology": user.foot_morphology,
                "medical_history": user.medical_history,
            }
        ]
    )


def numeric_vector(user: User, log: DailyLog) -> list[float]:
    """The 7 numeric feature values for a log, in NUMERIC_FEATURES order."""
    return [
        float(user.age),
        float(user.average_weekly_mileage),
        float(
            log.previous_week_km
            if log.previous_week_km is not None
            else user.average_weekly_mileage
        ),
        float(log.trailing_week_km),
        float(log.mileage_spike_pct if log.mileage_spike_pct is not None else 0.0),
        float(log.average_rpe),
        float(log.max_pain_score),
    ]
