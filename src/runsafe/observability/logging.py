"""Structured JSON logging via loguru.

The legacy code passed ``extra={...}`` as a keyword to ``logger.info``,
which loguru treats as an unused format argument — every structured field
was silently dropped. Use ``logger.bind(**fields)`` for structured context.
"""

from __future__ import annotations

import logging
import sys

from loguru import logger

from runsafe.config import Settings


class _InterceptHandler(logging.Handler):
    """Route stdlib logging (uvicorn, sqlalchemy, alembic) into loguru."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        logger.opt(depth=6, exception=record.exc_info).log(level, record.getMessage())


def configure_logging(settings: Settings) -> None:
    logger.remove()
    logger.add(sys.stderr, level=settings.log_level)
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    logger.add(
        settings.log_dir / "runsafe_observability.json",
        level=settings.log_level,
        serialize=True,
        rotation="10 MB",
        retention="14 days",
        compression="gz",
        enqueue=True,
    )
    logging.basicConfig(handlers=[_InterceptHandler()], level=0, force=True)
