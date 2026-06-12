"""Recommendation and explainability routes — the full hybrid pipeline.

The legacy endpoint hardcoded the model output ("High"), mocked SHAP, and
returned fabricated explanation history. This module runs the real pipeline:
feature build → foundational/personalized inference → ACWR guardrail →
SHAP narration → persisted explanation snapshot.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime

from fastapi import APIRouter
from loguru import logger

from runsafe.api.deps import (
    CacheDep,
    DbDep,
    LocaleDep,
    PageDep,
    PredictorDep,
    SettingsDep,
    UserDep,
)
from runsafe.api.errors import NotFoundError, ServiceUnavailableError
from runsafe.db.repositories import DailyLogRepository, ExplanationRepository
from runsafe.domain import guardrail
from runsafe.domain.acwr import CHRONIC_WINDOW_DAYS
from runsafe.i18n import translate
from runsafe.schemas import ExplanationRead, Page, RecommendationRead
from runsafe.schemas.recommendations import ExplanationInfo, GuardrailInfo

router = APIRouter(prefix="/users/{user_id}", tags=["recommendations"])


@router.get("/recommendation", response_model=RecommendationRead)
def get_recommendation(
    user: UserDep,
    db: DbDep,
    cache: CacheDep,
    settings: SettingsDep,
    predictor: PredictorDep,
    locale: LocaleDep,
) -> RecommendationRead:
    """Run the hybrid pipeline and return a safety-checked recommendation."""
    if predictor is None:
        raise ServiceUnavailableError("error.model_unavailable")

    cache_key = f"user:{user.id}:recommendation:{locale}"
    cached = cache.get(cache_key)
    if cached is not None:
        return RecommendationRead.model_validate(cached)

    started = time.perf_counter()
    today = datetime.now(UTC).date()
    log_repo = DailyLogRepository(db)
    recent_logs = log_repo.recent(user.id, CHRONIC_WINDOW_DAYS, today=today)
    if not recent_logs:
        raise NotFoundError("error.no_training_logs", user_id=user.id)

    latest_log = recent_logs[-1]
    prediction = predictor.predict(user, latest_log, locale=locale)

    daily_loads = log_repo.daily_load_series(user.id, CHRONIC_WINDOW_DAYS, today=today)
    decision = guardrail.evaluate(
        prediction.risk_level,
        daily_loads,
        user.average_weekly_mileage,
        acwr_threshold=settings.acwr_threshold,
        days_of_history=log_repo.days_of_history(user.id, today=today),
    )

    explanation_info: ExplanationInfo | None = None
    if prediction.explanation is not None:
        explanation_info = ExplanationInfo(
            dominant_feature=prediction.explanation.dominant_feature,
            message=prediction.explanation.message,
            shap_values=prediction.explanation.shap_values,
        )

    ExplanationRepository(db).create(
        user_id=user.id,
        risk_level=str(decision.risk_level),
        overridden=decision.overridden,
        dominant_feature=(
            prediction.explanation.dominant_feature if prediction.explanation else "unavailable"
        ),
        shap_values=prediction.explanation.shap_values if prediction.explanation else None,
    )
    db.commit()

    logger.bind(
        user_id=user.id,
        ml_prediction=str(prediction.risk_level),
        model_source=prediction.source,
        overridden=decision.overridden,
        rule=decision.rule_key,
        duration_ms=round((time.perf_counter() - started) * 1000, 1),
    ).info("Recommendation generated")

    response = RecommendationRead(
        risk_level=str(decision.risk_level),
        recommendation=translate(decision.recommendation_key, locale),
        model_source=prediction.source,
        probabilities=prediction.probabilities,
        guardrail=GuardrailInfo(
            overridden=decision.overridden,
            rule=translate(decision.rule_key, locale, **decision.rule_params),
            acwr=round(decision.acwr.acwr, 3),
            acwr_threshold=settings.acwr_threshold,
        ),
        explanation=explanation_info,
    )
    cache.set(cache_key, response.model_dump(), settings.cache_ttl_seconds)
    return response


@router.get("/explanations", response_model=Page[ExplanationRead])
def list_explanations(user: UserDep, db: DbDep, page: PageDep) -> Page[ExplanationRead]:
    """Timeline of persisted risk-factor explanations (real data, paginated)."""
    items, total = ExplanationRepository(db).list_page(
        user.id, offset=page.offset, limit=page.limit
    )
    return Page(
        items=[ExplanationRead.model_validate(item) for item in items],
        total=total,
        offset=page.offset,
        limit=page.limit,
    )
