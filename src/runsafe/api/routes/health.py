"""Liveness/readiness and version endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request
from sqlalchemy import text

import runsafe
from runsafe.api.deps import DbDep

router = APIRouter(tags=["meta"])


@router.get("/health")
def health(request: Request, db: DbDep) -> dict[str, object]:
    db.execute(text("SELECT 1"))
    return {
        "status": "ok",
        "database": "ok",
        "model_loaded": request.app.state.predictor is not None,
    }


@router.get("/version")
def version() -> dict[str, str]:
    return {"name": "runsafe", "version": runsafe.__version__}
