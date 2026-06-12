"""Shared fixtures: isolated settings, database, and a trained model.

The foundational model is trained once per session from a small synthetic
dataset; each test gets a fresh database and a private copy of the model
directory so N=1 artifacts written by one test never leak into another.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from runsafe.config import get_settings
from runsafe.db.engine import reset_engine_caches
from runsafe.db.models import Base
from runsafe.ml.foundational import (
    METADATA_FILENAME,
    PIPELINE_FILENAME,
    load_training_frame,
    train_foundational_model,
)
from runsafe.ml.synthetic import generate_synthetic_data


@pytest.fixture(scope="session")
def trained_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train the foundational model once for the whole session."""
    base = tmp_path_factory.mktemp("model-training")
    engine = create_engine(f"sqlite:///{base}/train.db")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    with session_factory() as session:
        generate_synthetic_data(session, n_users=120, seed=7)
    model_dir = base / "models"
    train_foundational_model(load_training_frame(engine), model_dir)
    return model_dir


@pytest.fixture
def model_dir(trained_model_dir: Path, tmp_path: Path) -> Path:
    """Per-test copy of the trained artifacts (isolates N=1 weights)."""
    target = tmp_path / "models"
    target.mkdir()
    for filename in (PIPELINE_FILENAME, METADATA_FILENAME):
        shutil.copy(trained_model_dir / filename, target / filename)
    return target


@pytest.fixture
def app_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_dir: Path
) -> Iterator[None]:
    """Point the application at a fresh database and isolated directories."""
    monkeypatch.setenv("RUNSAFE_ENVIRONMENT", "test")
    monkeypatch.setenv("RUNSAFE_DATABASE_URL", f"sqlite:///{tmp_path}/test.db")
    monkeypatch.setenv("RUNSAFE_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("RUNSAFE_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("RUNSAFE_RATE_LIMIT", "100000/minute")
    monkeypatch.setenv("RUNSAFE_CORS_ORIGINS", '["http://testserver.example"]')
    get_settings.cache_clear()
    reset_engine_caches()

    from runsafe.db.engine import get_engine

    Base.metadata.create_all(get_engine())
    yield
    get_settings.cache_clear()
    reset_engine_caches()


@pytest.fixture
def client(app_env: None) -> Iterator[TestClient]:
    from runsafe.api.app import create_app

    with TestClient(create_app()) as test_client:
        yield test_client


@pytest.fixture
def user_id(client: TestClient) -> int:
    response = client.post(
        "/api/v1/users",
        json={
            "age": 34,
            "foot_morphology": "flat_arched",
            "medical_history": "History of knee problems",
            "average_weekly_mileage": 30,
        },
    )
    assert response.status_code == 201
    return int(response.json()["id"])
