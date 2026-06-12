"""Shared schema primitives."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Page[T](BaseModel):
    """Offset/limit pagination envelope."""

    items: list[T]
    total: int = Field(ge=0)
    offset: int = Field(ge=0)
    limit: int = Field(ge=1)


class ProblemDetail(BaseModel):
    """RFC 9457 problem details — the error contract for every endpoint."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "type": "about:blank",
                "title": "Not Found",
                "status": 404,
                "detail": "User 42 does not exist.",
            }
        }
    )

    type: str = "about:blank"
    title: str
    status: int
    detail: str | None = None
