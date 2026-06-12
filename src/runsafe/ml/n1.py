"""Personalized (N=1) injury model: architecture, replay buffer, fine-tuning.

Real users have no ground-truth injury labels, so fine-tuning uses
pseudo-labels distilled from the foundational model's predictions, weighted
by recency (7-day half-life). The min/max scaling parameters fitted on the
replay buffer are persisted with the weights — the legacy design scaled the
training buffer but had no way to apply the same scaling at inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from pydantic import BaseModel
from torch import nn, optim
from torch.optim.lr_scheduler import ExponentialLR

from runsafe.domain.risk import NUM_CLASSES, RiskLevel
from runsafe.ml.features import N1_FEATURE_NAMES

WINDOW_DAYS = 30
HALF_LIFE_DAYS = 7.0

#: Rest-day input: zero numeric load, foundational probabilities pinned to
#: 100% Low (CLASS_ORDER index 0).
REST_DAY_PROBS = (1.0, 0.0, 0.0)


class NNConfig(BaseModel):
    input_size: int = len(N1_FEATURE_NAMES)
    hidden_layer_size: int = 64
    output_size: int = NUM_CLASSES
    dropout_rate: float = 0.4


class PersonalizedInjuryModel(nn.Module):
    def __init__(self, config: NNConfig | None = None) -> None:
        super().__init__()
        config = config or NNConfig()
        self.network = nn.Sequential(
            nn.Linear(config.input_size, config.hidden_layer_size),
            nn.Dropout(config.dropout_rate),
            nn.ReLU(),
            nn.Linear(config.hidden_layer_size, config.output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)  # type: ignore[no-any-return]

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.softmax(self.forward(x), dim=1)


@dataclass(frozen=True)
class N1Sample:
    """One replay-buffer day: features in N1_FEATURE_NAMES order + class."""

    days_ago: int
    features: tuple[float, ...]
    target_class: int


@dataclass(frozen=True)
class ReplayBuffer:
    features: torch.Tensor
    targets: torch.Tensor
    sample_weights: torch.Tensor
    class_weights: torch.Tensor
    feature_min: np.ndarray
    feature_max: np.ndarray


def rest_day_features(input_size: int = len(N1_FEATURE_NAMES)) -> tuple[float, ...]:
    values = [0.0] * input_size
    values[-3:] = list(REST_DAY_PROBS)
    return tuple(values)


def build_replay_buffer(samples: list[N1Sample], window_days: int = WINDOW_DAYS) -> ReplayBuffer:
    """Assemble a fixed-window buffer, interpolating missing days as rest days."""
    by_day = {sample.days_ago: sample for sample in samples if sample.days_ago < window_days}

    raw_features: list[tuple[float, ...]] = []
    targets: list[int] = []
    sample_weights: list[float] = []
    class_counts = dict.fromkeys(range(NUM_CLASSES), 0)

    for days_ago in range(window_days):
        sample_weights.append(0.5 ** (days_ago / HALF_LIFE_DAYS))
        sample = by_day.get(days_ago)
        if sample is not None:
            raw_features.append(sample.features)
            targets.append(sample.target_class)
            class_counts[sample.target_class] += 1
        else:
            raw_features.append(rest_day_features())
            targets.append(RiskLevel.LOW.class_index)
            class_counts[RiskLevel.LOW.class_index] += 1

    features = np.asarray(raw_features, dtype=np.float64)
    feature_min = features.min(axis=0)
    feature_max = features.max(axis=0)
    range_values = np.where(feature_max - feature_min == 0, 1.0, feature_max - feature_min)
    scaled = (features - feature_min) / range_values

    # Inverse-frequency class weights with +1 smoothing
    class_weights = [
        window_days / (NUM_CLASSES * (class_counts[i] + 1)) for i in range(NUM_CLASSES)
    ]

    return ReplayBuffer(
        features=torch.tensor(scaled, dtype=torch.float32),
        targets=torch.tensor(targets, dtype=torch.long),
        sample_weights=torch.tensor(sample_weights, dtype=torch.float32),
        class_weights=torch.tensor(class_weights, dtype=torch.float32),
        feature_min=feature_min,
        feature_max=feature_max,
    )


def fine_tune(
    model: PersonalizedInjuryModel,
    buffer: ReplayBuffer,
    *,
    epochs: int = 20,
    learning_rate: float = 0.01,
) -> float:
    """Run the N=1 fine-tuning loop; returns the final weighted loss."""
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = ExponentialLR(optimizer, gamma=0.9)
    # reduction='none' so per-sample recency weights can be applied
    criterion = nn.CrossEntropyLoss(weight=buffer.class_weights, reduction="none")

    final_loss = 0.0
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(buffer.features)
        weighted_loss = (criterion(logits, buffer.targets) * buffer.sample_weights).mean()
        weighted_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        final_loss = float(weighted_loss.detach())

    model.eval()
    return final_loss


def save_n1_artifact(model: PersonalizedInjuryModel, buffer: ReplayBuffer, path: Path) -> None:
    """Persist weights together with the scaling parameters used to train them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_min": torch.tensor(buffer.feature_min, dtype=torch.float32),
            "feature_max": torch.tensor(buffer.feature_max, dtype=torch.float32),
        },
        path,
    )
    logger.bind(path=str(path)).info("Saved personalized model artifact")


@dataclass(frozen=True)
class N1Artifact:
    model: PersonalizedInjuryModel
    feature_min: np.ndarray
    feature_max: np.ndarray

    @classmethod
    def load(cls, path: Path) -> N1Artifact:
        # weights_only=True: never unpickle arbitrary objects from disk
        payload = torch.load(path, weights_only=True)
        model = PersonalizedInjuryModel()
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return cls(
            model=model,
            feature_min=payload["feature_min"].numpy().astype(np.float64),
            feature_max=payload["feature_max"].numpy().astype(np.float64),
        )

    def scale(self, raw_features: np.ndarray) -> torch.Tensor:
        """Apply the buffer's min-max scaling to inference-time features."""
        range_values = np.where(
            self.feature_max - self.feature_min == 0, 1.0, self.feature_max - self.feature_min
        )
        scaled = np.clip((raw_features - self.feature_min) / range_values, 0.0, 1.0)
        return torch.tensor(scaled, dtype=torch.float32)
