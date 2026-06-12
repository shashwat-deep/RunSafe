"""Application errors and RFC 9457 problem-details handlers.

The legacy API returned ``HTTPException(status_code=500, detail=str(e))``,
leaking internal exception text (paths, SQL, driver errors) to clients.
Unexpected errors now log with full context server-side and return a
generic localized message.
"""

from __future__ import annotations

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from loguru import logger

from runsafe.i18n import negotiate_locale, translate


class AppError(Exception):
    """Base for expected, user-presentable failures."""

    status_code = status.HTTP_400_BAD_REQUEST
    title = "Bad Request"

    def __init__(self, message_key: str, **params: object) -> None:
        self.message_key = message_key
        self.params = params
        super().__init__(message_key)


class NotFoundError(AppError):
    status_code = status.HTTP_404_NOT_FOUND
    title = "Not Found"


class ConflictError(AppError):
    status_code = status.HTTP_409_CONFLICT
    title = "Conflict"


class ServiceUnavailableError(AppError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    title = "Service Unavailable"


def _problem(status_code: int, title: str, detail: str | None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"type": "about:blank", "title": title, "status": status_code, "detail": detail},
        media_type="application/problem+json",
    )


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(request: Request, exc: AppError) -> JSONResponse:
        locale = negotiate_locale(request.headers.get("accept-language"))
        return _problem(
            exc.status_code, exc.title, translate(exc.message_key, locale, **exc.params)
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        detail = "; ".join(
            f"{'.'.join(str(loc) for loc in err['loc'])}: {err['msg']}" for err in exc.errors()
        )
        return _problem(status.HTTP_422_UNPROCESSABLE_CONTENT, "Validation Error", detail)

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.opt(exception=exc).bind(path=request.url.path).error("Unhandled exception")
        locale = negotiate_locale(request.headers.get("accept-language"))
        return _problem(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "Internal Server Error",
            translate("error.internal", locale),
        )
