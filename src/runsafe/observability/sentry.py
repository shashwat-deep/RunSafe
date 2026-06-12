"""Optional Sentry telemetry — active only when RUNSAFE_SENTRY_DSN is set
and the ``telemetry`` extra is installed. Absence of either is a silent no-op
so local development never requires an external service.
"""

from __future__ import annotations

from loguru import logger

from runsafe.config import Settings


def init_sentry(settings: Settings) -> bool:
    if not settings.sentry_dsn:
        return False
    try:
        import sentry_sdk
    except ImportError:
        logger.warning("RUNSAFE_SENTRY_DSN is set but sentry-sdk is not installed; skipping")
        return False
    sentry_sdk.init(
        dsn=settings.sentry_dsn,
        environment=settings.environment,
        traces_sample_rate=0.1,
        send_default_pii=False,  # medical_history must never leave the system
    )
    logger.info("Sentry telemetry initialized")
    return True
