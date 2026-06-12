"""Injury-risk levels and their canonical class encoding.

This module is the single source of truth for how risk levels map to model
class indices. The legacy code relied on sklearn's ``LabelEncoder``, which
sorts alphabetically (High=0, Low=1, Medium=2) while downstream components
assumed Low=0, Medium=1, High=2 — a silent cross-component mismatch. The
encoding below is explicit, ordered by severity, and shared by training,
serving, and explanation code.
"""

from __future__ import annotations

from enum import StrEnum


class RiskLevel(StrEnum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"

    @property
    def class_index(self) -> int:
        return CLASS_ORDER.index(self)

    @classmethod
    def from_class_index(cls, index: int) -> RiskLevel:
        return CLASS_ORDER[index]

    @property
    def recommendation_key(self) -> str:
        """i18n catalog key for this level's training recommendation."""
        return f"recommendation.{self.name.lower()}"


#: Canonical class order: index in every probability vector and label array.
CLASS_ORDER: tuple[RiskLevel, RiskLevel, RiskLevel] = (
    RiskLevel.LOW,
    RiskLevel.MEDIUM,
    RiskLevel.HIGH,
)

NUM_CLASSES = len(CLASS_ORDER)
