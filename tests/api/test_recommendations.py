"""Recommendation pipeline: real inference, guardrail, SHAP, persistence."""

from datetime import UTC, datetime, timedelta


def _log_days(client, user_id, schedule):
    today = datetime.now(UTC).date()
    n = len(schedule)
    for i, (km, rpe, pain) in enumerate(schedule):
        response = client.post(
            f"/api/v1/users/{user_id}/logs",
            json={
                "log_date": (today - timedelta(days=n - 1 - i)).isoformat(),
                "distance_km": km,
                "average_rpe": rpe,
                "max_pain_score": pain,
            },
        )
        assert response.status_code == 201, response.text


def test_recommendation_without_logs_is_404(client, user_id):
    response = client.get(f"/api/v1/users/{user_id}/recommendation")
    assert response.status_code == 404


def test_spiking_user_gets_guardrail_override(client, user_id):
    schedule = [(4.0, 6, 1)] * 7 + [(14.0, 9, 4)] * 3
    _log_days(client, user_id, schedule)
    body = client.get(f"/api/v1/users/{user_id}/recommendation").json()
    assert body["risk_level"] == "High"
    assert body["guardrail"]["overridden"] is True
    assert body["guardrail"]["acwr"] > 1.5
    assert body["recommendation"] == "Reduce training load by 20% or take a rest day."
    assert set(body["probabilities"]) == {"Low", "Medium", "High"}
    assert body["model_source"] in {"foundational", "personalized"}


def test_explanation_present_and_persisted(client, user_id):
    _log_days(client, user_id, [(4.0, 6, 1)] * 4)
    body = client.get(f"/api/v1/users/{user_id}/recommendation").json()
    assert body["explanation"] is not None
    assert body["explanation"]["dominant_feature"]

    history = client.get(f"/api/v1/users/{user_id}/explanations").json()
    assert history["total"] == 1
    entry = history["items"][0]
    assert entry["risk_level"] == body["risk_level"]
    assert entry["dominant_feature"] == body["explanation"]["dominant_feature"]


def test_recommendation_localized(client, user_id):
    schedule = [(4.0, 6, 1)] * 7 + [(14.0, 9, 4)] * 3
    _log_days(client, user_id, schedule)
    body = client.get(
        f"/api/v1/users/{user_id}/recommendation",
        headers={"Accept-Language": "es-ES,es;q=0.9"},
    ).json()
    assert body["recommendation"] == "Reduzca la carga un 20% o tome un día de descanso."


def test_recommendation_cached_per_locale(client, user_id):
    _log_days(client, user_id, [(4.0, 6, 1)] * 3)
    first = client.get(f"/api/v1/users/{user_id}/recommendation").json()
    second = client.get(f"/api/v1/users/{user_id}/recommendation").json()
    assert first == second
    # cached responses must not duplicate persisted explanations
    history = client.get(f"/api/v1/users/{user_id}/explanations").json()
    assert history["total"] == 1
