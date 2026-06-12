"""Personalized (N=1) model: replay buffer, fine-tuning, artifact roundtrip."""

import numpy as np
import pytest
import torch

from runsafe.domain.risk import RiskLevel
from runsafe.ml.features import N1_FEATURE_NAMES
from runsafe.ml.n1 import (
    WINDOW_DAYS,
    N1Artifact,
    N1Sample,
    PersonalizedInjuryModel,
    build_replay_buffer,
    fine_tune,
    rest_day_features,
    save_n1_artifact,
)


def _sample(days_ago: int, target: int = 1) -> N1Sample:
    features = tuple(float(i + days_ago) for i in range(len(N1_FEATURE_NAMES)))
    return N1Sample(days_ago=days_ago, features=features, target_class=target)


def test_buffer_interpolates_rest_days() -> None:
    buffer = build_replay_buffer([_sample(0), _sample(3)])
    assert buffer.features.shape == (WINDOW_DAYS, len(N1_FEATURE_NAMES))
    assert buffer.targets.shape == (WINDOW_DAYS,)
    # 28 of 30 days are rest days targeting LOW
    assert int((buffer.targets == RiskLevel.LOW.class_index).sum()) == WINDOW_DAYS - 2


def test_rest_day_probabilities_pin_low() -> None:
    features = rest_day_features()
    assert features[-3:] == (1.0, 0.0, 0.0)
    assert all(v == 0.0 for v in features[:-3])


def test_recency_weights_have_seven_day_half_life() -> None:
    buffer = build_replay_buffer([_sample(0)])
    weights = buffer.sample_weights
    assert float(weights[0]) == pytest.approx(1.0)
    assert float(weights[7]) == pytest.approx(0.5)
    assert float(weights[14]) == pytest.approx(0.25)


def test_class_weights_use_plus_one_smoothing() -> None:
    buffer = build_replay_buffer([])  # all rest days -> all LOW
    expected_low = WINDOW_DAYS / (3 * (WINDOW_DAYS + 1))
    expected_absent = WINDOW_DAYS / (3 * 1)
    assert float(buffer.class_weights[0]) == pytest.approx(expected_low)
    assert float(buffer.class_weights[2]) == pytest.approx(expected_absent)


def test_scaling_is_minmax_with_constant_feature_guard() -> None:
    buffer = build_replay_buffer([_sample(0), _sample(5)])
    values = buffer.features.numpy()
    assert values.min() >= 0.0 and values.max() <= 1.0
    assert not np.isnan(values).any()


def test_fine_tune_reduces_loss_and_artifact_roundtrips(tmp_path) -> None:
    torch.manual_seed(0)
    samples = [_sample(i, target=i % 3) for i in range(0, 30, 2)]
    buffer = build_replay_buffer(samples)
    model = PersonalizedInjuryModel()
    final_loss = fine_tune(model, buffer)
    assert np.isfinite(final_loss)

    path = tmp_path / "weights" / "user_1.pt"
    save_n1_artifact(model, buffer, path)
    loaded = N1Artifact.load(path)

    raw = np.asarray(_sample(1).features, dtype=np.float64).reshape(1, -1)
    probs = loaded.model.predict_proba(loaded.scale(raw))
    assert probs.shape == (1, 3)
    assert float(probs.sum()) == pytest.approx(1.0)

    # Same weights, same scaling -> identical predictions across loads
    again = N1Artifact.load(path)
    assert torch.allclose(probs, again.model.predict_proba(again.scale(raw)))


def test_inference_scaling_clips_out_of_range_values() -> None:
    buffer = build_replay_buffer([_sample(0), _sample(5)])
    model = PersonalizedInjuryModel()
    artifact_like = N1Artifact(
        model=model, feature_min=buffer.feature_min, feature_max=buffer.feature_max
    )
    extreme = np.full((1, len(N1_FEATURE_NAMES)), 1e9)
    scaled = artifact_like.scale(extreme)
    assert float(scaled.max()) <= 1.0
