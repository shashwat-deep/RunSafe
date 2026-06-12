"""Health, version, root, and cross-cutting response behavior."""

import runsafe


def test_health(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "database": "ok", "model_loaded": True}


def test_version_matches_package(client):
    assert client.get("/version").json()["version"] == runsafe.__version__


def test_security_headers_on_api_responses(client):
    response = client.get("/health")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["content-security-policy"].startswith("default-src 'none'")


def test_docs_get_relaxed_csp(client):
    response = client.get("/docs")
    assert response.status_code == 200
    assert "cdn.jsdelivr.net" in response.headers["content-security-policy"]


def test_root_is_localized(client):
    en = client.get("/").json()["message"]
    es = client.get("/", headers={"Accept-Language": "es"}).json()["message"]
    assert en.startswith("Welcome")
    assert es.startswith("Bienvenido")


def test_internal_errors_do_not_leak_details(app_env, monkeypatch):
    from fastapi.testclient import TestClient

    from runsafe.api.app import create_app
    from runsafe.api.routes import health as health_module

    def boom(*args, **kwargs):
        raise RuntimeError("secret database path /var/lib/private")

    monkeypatch.setattr(health_module, "text", boom)
    with TestClient(create_app(), raise_server_exceptions=False) as client:
        response = client.get("/health")
    assert response.status_code == 500
    assert "secret" not in response.text
    assert response.json()["detail"] == "An internal error occurred. It has been logged."
