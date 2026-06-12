"""Canonical risk-class encoding."""

import pytest

from runsafe.domain.risk import CLASS_ORDER, NUM_CLASSES, RiskLevel


def test_class_order_is_severity_order() -> None:
    assert CLASS_ORDER == (RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH)
    assert NUM_CLASSES == 3


@pytest.mark.parametrize("level", list(RiskLevel))
def test_index_roundtrip(level: RiskLevel) -> None:
    assert RiskLevel.from_class_index(level.class_index) is level


def test_not_alphabetical_encoding() -> None:
    """Guard against regressing to sklearn LabelEncoder's alphabetical order."""
    assert RiskLevel.HIGH.class_index == 2  # alphabetical would make this 0
    assert RiskLevel.LOW.class_index == 0


def test_recommendation_keys() -> None:
    assert RiskLevel.MEDIUM.recommendation_key == "recommendation.medium"
