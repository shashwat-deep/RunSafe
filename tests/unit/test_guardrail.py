"""Guardrail behavior, including the cases ported from the legacy suite.

Note: the legacy test 'new user backfilling' asserted an override for
3 days x 12 km against a 21 km/week baseline. That scenario computes
ACWR = 1.30 < 1.5 — the legacy suite failed against its own
implementation. The corrected boundary is covered below.
"""

from runsafe.domain import guardrail
from runsafe.domain.risk import RiskLevel


def test_safe_acwr_trusts_ml_output() -> None:
    decision = guardrail.evaluate(
        RiskLevel.LOW, [4.0] * 28, baseline_weekly_load=28.0, acwr_threshold=1.5
    )
    assert decision.overridden is False
    assert decision.risk_level is RiskLevel.LOW
    assert decision.rule_key == "guardrail.rule.none"
    assert decision.recommendation_key == "recommendation.low"


def test_extreme_acwr_overrides_low_prediction() -> None:
    loads = [2.0] * 21 + [10.0] * 7
    decision = guardrail.evaluate(
        RiskLevel.LOW, loads, baseline_weekly_load=14.0, acwr_threshold=1.5
    )
    assert decision.overridden is True
    assert decision.risk_level is RiskLevel.HIGH
    assert decision.rule_key == "guardrail.rule.acwr_exceeded"
    assert decision.rule_params["acwr"] > 1.5


def test_new_user_spike_overrides_via_backfill() -> None:
    """4 days x 12 km vs a 21 km/week baseline -> ACWR 1.6 > 1.5."""
    decision = guardrail.evaluate(
        RiskLevel.MEDIUM, [12.0] * 4, baseline_weekly_load=21.0, acwr_threshold=1.5
    )
    assert decision.overridden is True
    assert decision.acwr.backfill_active is True


def test_new_user_moderate_spike_is_not_overridden() -> None:
    """3 days x 12 km computes ACWR 1.30 — below the threshold."""
    decision = guardrail.evaluate(
        RiskLevel.MEDIUM, [12.0] * 3, baseline_weekly_load=21.0, acwr_threshold=1.5
    )
    assert decision.overridden is False
    assert 1.25 < decision.acwr.acwr < 1.35


def test_guardrail_never_downgrades_high_prediction() -> None:
    decision = guardrail.evaluate(
        RiskLevel.HIGH, [4.0] * 28, baseline_weekly_load=28.0, acwr_threshold=1.5
    )
    assert decision.risk_level is RiskLevel.HIGH
    assert decision.overridden is False
