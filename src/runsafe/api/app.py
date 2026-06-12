"""Application factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

import runsafe
from runsafe.api.errors import register_exception_handlers
from runsafe.api.middleware import SecurityHeadersMiddleware
from runsafe.api.routes import health, logs, recommendations, users
from runsafe.cache.backend import build_cache
from runsafe.config import Settings, get_settings
from runsafe.i18n import negotiate_locale, translate
from runsafe.ml.foundational import ModelNotAvailableError
from runsafe.ml.predictor import RiskPredictor
from runsafe.observability.logging import configure_logging
from runsafe.observability.sentry import init_sentry

_API_DESCRIPTION = """\
Running injury-risk prediction with a hybrid ML architecture:

* **Foundational model** — XGBoost trained on population data
* **Personalized (N=1) model** — per-athlete PyTorch fine-tuning
* **Safety guardrail** — ACWR rule that can only escalate risk
* **Explainability** — SHAP-backed narratives, persisted per recommendation
"""


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    try:
        app.state.predictor = RiskPredictor(settings.model_dir)
        logger.info("Risk model loaded")
    except ModelNotAvailableError as exc:
        app.state.predictor = None
        logger.warning(f"Serving without a model ({exc}); recommendation endpoint returns 503")
    yield


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings)
    init_sentry(settings)

    app = FastAPI(
        title="RunSafe API",
        version=runsafe.__version__,
        description=_API_DESCRIPTION,
        lifespan=_lifespan,
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url="/redoc" if settings.docs_enabled else None,
        openapi_tags=[
            {"name": "users", "description": "Athlete profiles and workload statistics"},
            {"name": "training-logs", "description": "Daily training logs"},
            {"name": "recommendations", "description": "Risk predictions and explanations"},
            {"name": "meta", "description": "Health and version"},
        ],
    )
    app.state.settings = settings
    app.state.cache = build_cache(settings)
    app.state.predictor = None

    # --- Rate limiting ---
    limiter = Limiter(key_func=get_remote_address, default_limits=[settings.rate_limit])
    app.state.limiter = limiter

    def _rate_limit_handler(request: Request, _exc: Exception) -> JSONResponse:
        locale = negotiate_locale(request.headers.get("accept-language"))
        return JSONResponse(
            status_code=429,
            content={
                "type": "about:blank",
                "title": "Too Many Requests",
                "status": 429,
                "detail": translate("error.rate_limited", locale),
            },
            media_type="application/problem+json",
        )

    app.add_exception_handler(RateLimitExceeded, _rate_limit_handler)
    app.add_middleware(SlowAPIMiddleware)

    # --- Security headers; HSTS only where TLS is guaranteed ---
    app.add_middleware(SecurityHeadersMiddleware, hsts=settings.is_production)

    # --- CORS: explicit origins only ('*' rejected at settings validation) ---
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "Accept-Language"],
        )

    register_exception_handlers(app)

    app.include_router(health.router)
    app.include_router(users.router, prefix=settings.api_v1_prefix)
    app.include_router(logs.router, prefix=settings.api_v1_prefix)
    app.include_router(recommendations.router, prefix=settings.api_v1_prefix)

    @app.get("/", tags=["meta"])
    def root(request: Request) -> dict[str, str]:
        locale = negotiate_locale(request.headers.get("accept-language"))
        return {"message": translate("api.welcome", locale)}

    return app
