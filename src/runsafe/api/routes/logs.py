"""Daily training-log routes."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, BackgroundTasks, status
from loguru import logger

from runsafe.api.deps import CacheDep, DbDep, PageDep, PredictorDep, SettingsDep, UserDep
from runsafe.api.errors import ConflictError
from runsafe.cache.backend import user_cache_prefix
from runsafe.db.engine import session_scope
from runsafe.db.models import User
from runsafe.db.repositories import DailyLogRepository
from runsafe.domain.acwr import CHRONIC_WINDOW_DAYS
from runsafe.schemas import DailyLogCreate, DailyLogRead, Page

router = APIRouter(prefix="/users/{user_id}/logs", tags=["training-logs"])


def _train_n1_in_background(user_id: int) -> None:
    """Background task: fine-tune the user's personalized model.

    Opens its own session — the request-scoped session is closed by the
    time background tasks run. The legacy version of this task was an
    empty stub that only logged success.
    """
    from runsafe.config import get_settings
    from runsafe.ml.predictor import RiskPredictor

    try:
        with session_scope() as session:
            user = session.get(User, user_id)
            if user is None:
                return
            today = datetime.now(UTC).date()
            logs = DailyLogRepository(session).recent(user_id, CHRONIC_WINDOW_DAYS, today=today)
            if not logs:
                return
            predictor = RiskPredictor(get_settings().model_dir)
            newest = max(log.log_date for log in logs)
            predictor.train_personalized(user, logs, today_logs_ago=(today - newest).days)
    except Exception:
        logger.bind(user_id=user_id).exception("N=1 background training failed")


@router.post("", response_model=DailyLogRead, status_code=status.HTTP_201_CREATED)
def create_log(
    payload: DailyLogCreate,
    user: UserDep,
    db: DbDep,
    cache: CacheDep,
    settings: SettingsDep,
    predictor: PredictorDep,
    background_tasks: BackgroundTasks,
) -> DailyLogRead:
    """Record a day's training; derives weekly aggregates server-side.

    Every ``RUNSAFE_N1_TRAINING_INTERVAL``-th log triggers asynchronous
    fine-tuning of the athlete's personalized model.
    """
    log_date = payload.log_date or datetime.now(UTC).date()
    repo = DailyLogRepository(db)
    if repo.exists_for_date(user.id, log_date):
        raise ConflictError("error.duplicate_log", log_date=log_date.isoformat())

    log = repo.create(
        user=user,
        log_date=log_date,
        distance_km=payload.distance_km,
        average_rpe=payload.average_rpe,
        max_pain_score=payload.max_pain_score,
    )
    db.commit()
    cache.delete_prefix(user_cache_prefix(user.id))

    log_count = repo.count_for_user(user.id)
    if predictor is not None and log_count % settings.n1_training_interval == 0:
        background_tasks.add_task(_train_n1_in_background, user.id)
        logger.bind(user_id=user.id, log_count=log_count).info(
            "Personalized model training scheduled"
        )

    return DailyLogRead.model_validate(log)


@router.get("", response_model=Page[DailyLogRead])
def list_logs(user: UserDep, db: DbDep, page: PageDep) -> Page[DailyLogRead]:
    items, total = DailyLogRepository(db).list_page(user.id, offset=page.offset, limit=page.limit)
    return Page(
        items=[DailyLogRead.model_validate(item) for item in items],
        total=total,
        offset=page.offset,
        limit=page.limit,
    )
