"""Acute:Chronic Workload Ratio (ACWR) computation.

Single source of truth for the ACWR math — previously duplicated (and
drifting) between ``guardrail.py`` and ``simulate_60_days.py``.

For athletes with fewer than ``CHRONIC_WINDOW_DAYS`` of history, the chronic
load is backfilled with a linearly phased-out blend of their self-reported
baseline, so a brand-new user with a huge acute spike is still flagged.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

ACUTE_WINDOW_DAYS = 7
CHRONIC_WINDOW_DAYS = 28


@dataclass(frozen=True, slots=True)
class AcwrResult:
    """Outcome of an ACWR computation, with its blending context."""

    acwr: float
    acute_daily_load: float
    chronic_daily_load: float
    baseline_blend_weight: float
    """Fraction of the chronic load taken from the stated baseline (0.0-1.0)."""

    @property
    def backfill_active(self) -> bool:
        return self.baseline_blend_weight > 0.0


def compute_acwr(
    daily_loads: Sequence[float],
    baseline_weekly_load: float,
    days_of_history: int | None = None,
) -> AcwrResult:
    """Compute ACWR from per-day loads (most recent last), with backfill.

    The acute load is the mean daily load over the trailing 7-day window
    (a window, not a per-entry mean: fewer than 7 entries still divide by 7,
    treating missing days as rest days). The chronic load blends actual
    history with the stated baseline until 28 days of data exist.

    ``days_of_history`` is how many days the athlete has been logging
    (defaults to the series length). Callers that pass a zero-filled
    fixed-width window MUST supply it, otherwise rest-day padding is
    indistinguishable from real history and the backfill never engages.
    """
    days_passed = min(
        days_of_history if days_of_history is not None else len(daily_loads),
        CHRONIC_WINDOW_DAYS,
    )

    acute_logs = daily_loads[-ACUTE_WINDOW_DAYS:]
    acute_daily = sum(acute_logs) / float(ACUTE_WINDOW_DAYS)

    actual_chronic_daily = sum(daily_loads) / days_passed if days_passed else 0.0
    baseline_daily = baseline_weekly_load / 7.0

    if days_passed < CHRONIC_WINDOW_DAYS:
        baseline_weight = (CHRONIC_WINDOW_DAYS - days_passed) / float(CHRONIC_WINDOW_DAYS)
    else:
        baseline_weight = 0.0

    chronic_daily = baseline_daily * baseline_weight + actual_chronic_daily * (
        1.0 - baseline_weight
    )

    acwr = acute_daily / chronic_daily if chronic_daily > 0 else 0.0

    return AcwrResult(
        acwr=acwr,
        acute_daily_load=acute_daily,
        chronic_daily_load=chronic_daily,
        baseline_blend_weight=baseline_weight,
    )
