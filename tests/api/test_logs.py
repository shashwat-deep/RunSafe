"""Training-log endpoints: derivation, constraints, pagination."""

from datetime import UTC, datetime, timedelta


def _post_log(client, user_id, log_date, km, rpe=6, pain=1):
    return client.post(
        f"/api/v1/users/{user_id}/logs",
        json={
            "log_date": log_date.isoformat(),
            "distance_km": km,
            "average_rpe": rpe,
            "max_pain_score": pain,
        },
    )


def test_weekly_aggregates_derived_server_side(client, user_id):
    today = datetime.now(UTC).date()
    for i in range(14):
        km = 2.0 if i < 7 else 4.0
        response = _post_log(client, user_id, today - timedelta(days=13 - i), km)
        assert response.status_code == 201
    body = response.json()
    assert body["trailing_week_km"] == 28.0
    assert body["previous_week_km"] == 14.0
    assert body["mileage_spike_pct"] == 100.0


def test_duplicate_day_log_conflicts(client, user_id):
    today = datetime.now(UTC).date()
    assert _post_log(client, user_id, today, 5.0).status_code == 201
    response = _post_log(client, user_id, today, 6.0)
    assert response.status_code == 409


def test_future_log_date_rejected(client, user_id):
    response = _post_log(client, user_id, datetime.now(UTC).date() + timedelta(days=2), 5.0)
    assert response.status_code == 422


def test_log_for_unknown_user_is_404(client):
    response = _post_log(client, 99999, datetime.now(UTC).date(), 5.0)
    assert response.status_code == 404


def test_out_of_range_rpe_rejected(client, user_id):
    response = client.post(
        f"/api/v1/users/{user_id}/logs",
        json={"distance_km": 5.0, "average_rpe": 11, "max_pain_score": 0},
    )
    assert response.status_code == 422


def test_pagination(client, user_id):
    today = datetime.now(UTC).date()
    for i in range(7):
        _post_log(client, user_id, today - timedelta(days=i), 3.0)
    page = client.get(f"/api/v1/users/{user_id}/logs?offset=0&limit=3").json()
    assert page["total"] == 7
    assert len(page["items"]) == 3
    # newest first
    assert page["items"][0]["log_date"] == today.isoformat()
    last_page = client.get(f"/api/v1/users/{user_id}/logs?offset=6&limit=3").json()
    assert len(last_page["items"]) == 1


def test_n1_artifact_created_after_interval(client, user_id, model_dir):
    today = datetime.now(UTC).date()
    for i in range(5):
        _post_log(client, user_id, today - timedelta(days=4 - i), 4.0)
    weights = model_dir / "n1_weights" / f"user_{user_id}.pt"
    assert weights.exists()
