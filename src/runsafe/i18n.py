"""Internationalization: a lightweight message catalog with English defaults.

User-facing strings live here, keyed by stable identifiers. Code passes keys
(and format parameters); presentation layers resolve them per locale.
Unknown locales fall back to English; unknown keys fall back to the key
itself so a missing translation can never raise in production.
"""

from __future__ import annotations

DEFAULT_LOCALE = "en"

_CATALOG: dict[str, dict[str, str]] = {
    "en": {
        "api.welcome": "Welcome to the RunSafe API. See /docs for interactive documentation.",
        "recommendation.low": "Safe to increase training load up to 10%.",
        "recommendation.medium": "Maintain current training load.",
        "recommendation.high": "Reduce training load by 20% or take a rest day.",
        "guardrail.rule.none": "None (ML output trusted)",
        "guardrail.rule.acwr_exceeded": (
            "ACWR_EXCEEDED (current ACWR: {acwr:.2f} > limit: {threshold:.2f})"
        ),
        "explanation.risk_driver": (
            "The primary factor driving your injury risk up is your '{feature}'. "
            "This metric is contributing the most heavily to your current high-risk profile."
        ),
        "explanation.protective": (
            "Your injury risk is currently stable. The strongest protective factor "
            "keeping your risk down right now is your '{feature}'."
        ),
        "explanation.unavailable": "An explanation is not available for this recommendation.",
        "error.user_not_found": "User {user_id} does not exist.",
        "error.no_training_logs": "No training logs found for user {user_id}.",
        "error.duplicate_log": "A log for {log_date} already exists for this user.",
        "error.model_unavailable": (
            "The risk model is not available. Train it with 'runsafe train'."
        ),
        "error.rate_limited": "Too many requests. Please slow down.",
        "error.internal": "An internal error occurred. It has been logged.",
        "feature.age": "Age",
        "feature.average_weekly_mileage": "Average Weekly Mileage",
        "feature.previous_week_km": "Previous Week Distance",
        "feature.trailing_week_km": "Current Week Distance",
        "feature.mileage_spike_pct": "Mileage Spike %",
        "feature.average_rpe": "Average RPE",
        "feature.max_pain_score": "Max Pain Score",
        "feature.prob_low": "Model Low-Risk Probability",
        "feature.prob_medium": "Model Medium-Risk Probability",
        "feature.prob_high": "Model High-Risk Probability",
    },
    # Demonstration locale; extend via the same key set.
    "es": {
        "api.welcome": "Bienvenido a la API de RunSafe. Consulte /docs para la documentación.",
        "recommendation.low": "Es seguro aumentar la carga de entrenamiento hasta un 10%.",
        "recommendation.medium": "Mantenga la carga de entrenamiento actual.",
        "recommendation.high": "Reduzca la carga un 20% o tome un día de descanso.",
    },
}


def translate(key: str, locale: str = DEFAULT_LOCALE, /, **params: object) -> str:
    """Resolve ``key`` for ``locale``, formatting with ``params``.

    Falls back to English, then to the raw key. Formatting errors fall back
    to the unformatted message rather than raising.
    """
    catalog = _CATALOG.get(locale) or {}
    message = catalog.get(key) or _CATALOG[DEFAULT_LOCALE].get(key) or key
    if params:
        try:
            return message.format(**params)
        except (KeyError, IndexError, ValueError):
            return message
    return message


def negotiate_locale(accept_language: str | None) -> str:
    """Pick the best supported locale from an ``Accept-Language`` header."""
    if not accept_language:
        return DEFAULT_LOCALE
    for part in accept_language.split(","):
        tag = part.split(";")[0].strip().lower()
        primary = tag.split("-")[0]
        if primary in _CATALOG:
            return primary
    return DEFAULT_LOCALE
