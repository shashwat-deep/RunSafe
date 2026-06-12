"""Latency benchmark for the RunSafe API (in-process, TestClient).

Measures p50/p95 per endpoint, cold vs cached where applicable.
Usage: uv run python scripts/benchmark.py
"""

from __future__ import annotations

import statistics
import time
from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient


def _percentiles(samples: list[float]) -> tuple[float, float]:
    return (
        statistics.median(samples),
        statistics.quantiles(samples, n=20)[18] if len(samples) >= 20 else max(samples),
    )


def _timed(client: TestClient, method: str, url: str, n: int = 50, **kwargs: object) -> list[float]:
    samples = []
    for _ in range(n):
        start = time.perf_counter()
        response = client.request(method, url, **kwargs)
        samples.append((time.perf_counter() - start) * 1000)
        assert response.status_code < 500, response.text
    return samples


def main() -> None:
    from runsafe.api.app import create_app

    rows: list[tuple[str, float, float]] = []
    with TestClient(create_app()) as client:
        user = client.post(
            "/api/v1/users",
            json={
                "age": 30,
                "foot_morphology": "normal",
                "medical_history": "No significant health issues",
                "average_weekly_mileage": 30,
            },
        ).json()
        uid = user["id"]
        today = datetime.now(UTC).date()
        for i in range(14):
            client.post(
                f"/api/v1/users/{uid}/logs",
                json={
                    "log_date": (today - timedelta(days=13 - i)).isoformat(),
                    "distance_km": 4.0,
                    "average_rpe": 6,
                    "max_pain_score": 1,
                },
            )

        rows.append(("GET /health", *_percentiles(_timed(client, "GET", "/health"))))
        rows.append(
            (
                "GET stats (cached)",
                *_percentiles(_timed(client, "GET", f"/api/v1/users/{uid}/stats")),
            )
        )

        # recommendation: cold (cache cleared each call) vs cached
        cold: list[float] = []
        for _ in range(15):
            client.app.state.cache.clear()
            cold.extend(_timed(client, "GET", f"/api/v1/users/{uid}/recommendation", n=1))
        rows.append(("GET recommendation (cold: model+SHAP)", *_percentiles(cold)))
        rows.append(
            (
                "GET recommendation (cached)",
                *_percentiles(_timed(client, "GET", f"/api/v1/users/{uid}/recommendation")),
            )
        )
        rows.append(
            ("GET logs page", *_percentiles(_timed(client, "GET", f"/api/v1/users/{uid}/logs")))
        )

    print(f"{'endpoint':45s} {'p50 ms':>8s} {'p95 ms':>8s}")
    for name, p50, p95 in rows:
        print(f"{name:45s} {p50:8.2f} {p95:8.2f}")


if __name__ == "__main__":
    main()
