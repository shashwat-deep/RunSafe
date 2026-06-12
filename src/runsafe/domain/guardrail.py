"""Rule-based safety guardrail wrapping ML risk predictions.

The guardrail intercepts the model's risk level and enforces biomechanical
constraints (ACWR). It can only escalate severity — an ML prediction is never
downgraded — so a model blind spot cannot expose an athlete to an unsafe
recommendation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from loguru import logger

from runsafe.domain.acwr import AcwrResult, compute_acwr
from runsafe.domain.risk import RiskLevel

DEFAULT_ACWR_THRESHOLD = 1.5


@dataclass(frozen=True, slots=True)
class GuardrailDecision:
    """The final, safety-checked recommendation."""

    risk_level: RiskLevel
    recommendation_key: str
    overridden: bool
    rule_key: str
    rule_params: dict[str, float]
    acwr: AcwrResult


def evaluate(
    ai_risk_level: RiskLevel,
    daily_loads: Sequence[float],
    baseline_weekly_load: float,
    acwr_threshold: float = DEFAULT_ACWR_THRESHOLD,
    days_of_history: int | None = None,
) -> GuardrailDecision:
    """Apply safety rules to an ML prediction and return the final decision."""
    acwr_result = compute_acwr(daily_loads, baseline_weekly_load, days_of_history)

    if acwr_result.acwr > acwr_threshold:
        logger.bind(
            acwr=round(acwr_result.acwr, 3),
            threshold=acwr_threshold,
            ml_prediction=str(ai_risk_level),
        ).warning("Guardrail triggered: ACWR exceeded, overriding ML output")
        return GuardrailDecision(
            risk_level=RiskLevel.HIGH,
            recommendation_key=RiskLevel.HIGH.recommendation_key,
            overridden=True,
            rule_key="guardrail.rule.acwr_exceeded",
            rule_params={"acwr": acwr_result.acwr, "threshold": acwr_threshold},
            acwr=acwr_result,
        )

    return GuardrailDecision(
        risk_level=ai_risk_level,
        recommendation_key=ai_risk_level.recommendation_key,
        overridden=False,
        rule_key="guardrail.rule.none",
        rule_params={},
        acwr=acwr_result,
    )
