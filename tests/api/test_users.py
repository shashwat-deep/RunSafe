"""User endpoints: creation, validation, stats."""

from datetime import UTC, datetime, timedelta


def test_create_user_returns_201_with_id(client):
    response = client.post(
        "/api/v1/users",
        json={
            "age": 25,
            "foot_morphology": "normal",
            "medical_history": "No significant health issues",
            "average_weekly_mileage": 21,
        },
    )
    assert response.status_code == 201
    body = response.json()
    assert body["id"] > 0
    assert "medical_history" not in body  # sensitive field not echoed


def test_create_user_rejects_out_of_range_values(client):
    response = client.post(
        "/api/v1/users",
        json={
            "age": 8,
            "foot_morphology": "webbed",
            "medical_history": "",
            "average_weekly_mileage": -5,
        },
    )
    assert response.status_code == 422
    assert response.json()["title"] == "Validation Error"


def test_get_unknown_user_is_problem_404(client):
    response = client.get("/api/v1/users/99999")
    assert response.status_code == 404
    body = response.json()
    assert body["status"] == 404
    assert "99999" in body["detail"]
    assert response.headers["content-type"].startswith("application/problem+json")


def test_stats_for_new_user_reports_backfill(client):
    # dedicated user: 21 km/week baseline makes the expected ACWR 1.30
    response = client.post(
        "/api/v1/users",
        json={
            "age": 25,
            "foot_morphology": "normal",
            "medical_history": "No significant health issues",
            "average_weekly_mileage": 21,
        },
    )
    uid = response.json()["id"]
    today = datetime.now(UTC).date()
    for offset, km in enumerate([12.0, 12.0, 12.0]):
        client.post(
            f"/api/v1/users/{uid}/logs",
            json={
                "log_date": (today - timedelta(days=2 - offset)).isoformat(),
                "distance_km": km,
                "average_rpe": 7,
                "max_pain_score": 1,
            },
        )
    stats = client.get(f"/api/v1/users/{uid}/stats").json()
    assert stats["backfill_active"] is True
    assert stats["acute_7day_load"] == 36.0
    assert 1.25 < stats["current_acwr"] < 1.35


def test_stats_cache_invalidated_by_new_log(client, user_id):
    today = datetime.now(UTC).date().isoformat()
    first = client.get(f"/api/v1/users/{user_id}/stats").json()
    assert first["acute_7day_load"] == 0.0
    client.post(
        f"/api/v1/users/{user_id}/logs",
        json={"log_date": today, "distance_km": 7.0, "average_rpe": 5, "max_pain_score": 0},
    )
    second = client.get(f"/api/v1/users/{user_id}/stats").json()
    assert second["acute_7day_load"] == 7.0
