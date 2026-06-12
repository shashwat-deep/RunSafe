"""FastAPI dependency wiring."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Query, Request
from sqlalchemy.orm import Session

from runsafe.api.errors import NotFoundError
from runsafe.cache.backend import CacheBackend
from runsafe.config import Settings, get_settings
from runsafe.db.engine import get_session_factory
from runsafe.db.models import User
from runsafe.i18n import negotiate_locale
from runsafe.ml.predictor import RiskPredictor


def get_db() -> Iterator[Session]:
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_cache(request: Request) -> CacheBackend:
    cache: CacheBackend = request.app.state.cache
    return cache


def get_predictor(request: Request) -> RiskPredictor | None:
    predictor: RiskPredictor | None = request.app.state.predictor
    return predictor


def get_locale(request: Request) -> str:
    return negotiate_locale(request.headers.get("accept-language"))


SettingsDep = Annotated[Settings, Depends(get_settings)]
DbDep = Annotated[Session, Depends(get_db)]
CacheDep = Annotated[CacheBackend, Depends(get_cache)]
PredictorDep = Annotated[RiskPredictor | None, Depends(get_predictor)]
LocaleDep = Annotated[str, Depends(get_locale)]


def get_existing_user(user_id: int, db: DbDep) -> User:
    user = db.get(User, user_id)
    if user is None:
        raise NotFoundError("error.user_not_found", user_id=user_id)
    return user


UserDep = Annotated[User, Depends(get_existing_user)]


class PageParams:
    def __init__(
        self,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
    ) -> None:
        self.offset = offset
        self.limit = limit


PageDep = Annotated[PageParams, Depends(PageParams)]
