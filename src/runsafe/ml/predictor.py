"""Risk prediction service: the real pipeline the API serves.

Replaces the legacy endpoint's hardcoded ``ai_predicted_risk = "High"``.
Uses the foundational XGBoost model for every user and, when a personalized
N=1 artifact exists for the user, refines the prediction with it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from loguru import logger

from runsafe.db.models import DailyLog, User
from runsafe.domain.risk import CLASS_ORDER, RiskLevel
from runsafe.ml import explainer as explainer_mod
from runsafe.ml.features import build_inference_frame, numeric_vector
from runsafe.ml.foundational import FoundationalModel
from runsafe.ml.n1 import (
    N1Artifact,
    N1Sample,
    PersonalizedInjuryModel,
    build_replay_buffer,
    fine_tune,
    save_n1_artifact,
)


@dataclass(frozen=True)
class PredictionResult:
    risk_level: RiskLevel
    probabilities: dict[str, float]
    source: str  # "foundational" | "personalized"
    explanation: explainer_mod.ExplanationResult | None


class RiskPredictor:
    """Loaded once at application startup; stateless across requests."""

    def __init__(self, model_dir: Path) -> None:
        self._model_dir = model_dir
        self._foundational = FoundationalModel.load(model_dir)

    def _n1_path(self, user: User) -> Path | None:
        if not user.n1_model_path:
            return None
        return self._model_dir / user.n1_model_path

    def predict(
        self, user: User, latest_log: DailyLog, *, locale: str = "en", explain: bool = True
    ) -> PredictionResult:
        frame = build_inference_frame(user, latest_log)
        foundational_probs = self._foundational.predict_proba(frame)[0]

        n1_path = self._n1_path(user)
        if n1_path is not None and n1_path.exists():
            artifact = N1Artifact.load(n1_path)
            raw = np.asarray(
                numeric_vector(user, latest_log) + foundational_probs.tolist(),
                dtype=np.float64,
            )
            probs_tensor = artifact.model.predict_proba(artifact.scale(raw.reshape(1, -1)))
            probabilities = probs_tensor[0].numpy()
            explanation = (
                explainer_mod.explain_personalized(artifact, raw, locale) if explain else None
            )
            source = "personalized"
        else:
            probabilities = foundational_probs
            explanation = (
                explainer_mod.explain_foundational(self._foundational, frame, locale)
                if explain
                else None
            )
            source = "foundational"

        risk_level = RiskLevel.from_class_index(int(np.argmax(probabilities)))
        return PredictionResult(
            risk_level=risk_level,
            probabilities={
                str(level): float(p) for level, p in zip(CLASS_ORDER, probabilities, strict=True)
            },
            source=source,
            explanation=explanation,
        )

    def train_personalized(self, user: User, logs: list[DailyLog], *, today_logs_ago: int) -> None:
        """Fine-tune the user's N=1 model from their recent logs.

        Targets are pseudo-labels distilled from the foundational model
        (real users have no ground-truth injury labels). ``today_logs_ago``
        anchors day-offsets: the most recent log is that many days ago.
        """
        if not logs:
            return
        newest = max(log.log_date for log in logs)
        samples: list[N1Sample] = []
        for log in logs:
            frame = build_inference_frame(log.user, log)
            probs = self._foundational.predict_proba(frame)[0]
            features = tuple(numeric_vector(log.user, log) + probs.tolist())
            samples.append(
                N1Sample(
                    days_ago=(newest - log.log_date).days + today_logs_ago,
                    features=features,
                    target_class=int(np.argmax(probs)),
                )
            )

        buffer = build_replay_buffer(samples)
        n1_path = self._n1_path(user)
        if n1_path is None:
            return
        model = PersonalizedInjuryModel()
        if n1_path.exists():
            model = N1Artifact.load(n1_path).model
        final_loss = fine_tune(model, buffer)
        save_n1_artifact(model, buffer, n1_path)
        logger.bind(user_id=user.id, final_loss=round(final_loss, 5)).info(
            "Personalized model fine-tuned"
        )
