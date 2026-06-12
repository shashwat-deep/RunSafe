"""SHAP explanations for both model tiers.

* Foundational XGBoost → ``shap.TreeExplainer`` on the fitted classifier,
  with one-hot columns re-aggregated to their parent categorical feature.
* Personalized N=1 torch model → ``shap.DeepExplainer`` with a
  ``GradientExplainer`` fallback.

Modern shap returns multi-class attributions either as a list of per-class
arrays or as one array with a trailing class axis depending on explainer and
version; :func:`_class_attributions` normalizes both. The legacy code indexed
``shap_values[2]`` assuming class 2 was "High" — under its alphabetical label
encoder, class 2 was actually "Medium".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from loguru import logger

from runsafe.domain.risk import RiskLevel
from runsafe.i18n import translate
from runsafe.ml.features import CATEGORICAL_FEATURES, FEATURE_DISPLAY_KEYS, N1_FEATURE_NAMES
from runsafe.ml.foundational import FoundationalModel
from runsafe.ml.n1 import N1Artifact

_POSITIVE_DRIVER_THRESHOLD = 0.01


@dataclass(frozen=True)
class ExplanationResult:
    dominant_feature: str
    """Stable feature identifier (machine-readable).)"""
    message: str
    """Localized, human-readable narrative."""
    shap_values: dict[str, float]


def _class_attributions(shap_output: object, class_index: int) -> np.ndarray:
    """Extract one sample's attribution vector for ``class_index``.

    Handles both historical (list of per-class arrays) and current
    (single array, trailing class axis) shap output layouts.
    """
    if isinstance(shap_output, list):
        return np.asarray(np.asarray(shap_output[class_index])[0])
    array = np.asarray(shap_output)
    if array.ndim == 3:  # (samples, features, classes)
        return np.asarray(array[0, :, class_index])
    if array.ndim == 2:  # (samples, features) — single-output edge case
        return np.asarray(array[0])
    msg = f"Unexpected SHAP output shape: {array.shape}"
    raise ValueError(msg)


def _narrate(feature_names: list[str], attributions: np.ndarray, locale: str) -> ExplanationResult:
    values = {name: float(val) for name, val in zip(feature_names, attributions, strict=True)}
    max_idx = int(np.argmax(attributions))
    if attributions[max_idx] > _POSITIVE_DRIVER_THRESHOLD:
        feature = feature_names[max_idx]
        message_key = "explanation.risk_driver"
    else:
        feature = feature_names[int(np.argmin(attributions))]
        message_key = "explanation.protective"
    display = translate(FEATURE_DISPLAY_KEYS.get(feature, feature), locale)
    return ExplanationResult(
        dominant_feature=feature,
        message=translate(message_key, locale, feature=display),
        shap_values=values,
    )


def explain_foundational(
    model: FoundationalModel, frame: pd.DataFrame, locale: str = "en"
) -> ExplanationResult | None:
    """Explain the High-risk probability of a foundational prediction."""
    import shap

    try:
        preprocessor = model.pipeline.named_steps["preprocessor"]
        classifier = model.pipeline.named_steps["classifier"]
        transformed = preprocessor.transform(frame)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        explainer = shap.TreeExplainer(classifier)
        attributions = _class_attributions(
            explainer.shap_values(transformed), RiskLevel.HIGH.class_index
        )

        # Re-aggregate one-hot encoded columns onto their parent feature so
        # narratives speak in domain terms, not 'cat__medical_history_...'
        raw_names = list(preprocessor.get_feature_names_out())
        aggregated: dict[str, float] = {}
        for name, value in zip(raw_names, attributions, strict=True):
            base = name.split("__", 1)[-1]
            for cat in CATEGORICAL_FEATURES:
                if base.startswith(f"{cat}_"):
                    base = cat
                    break
            aggregated[base] = aggregated.get(base, 0.0) + float(value)

        names = list(aggregated.keys())
        return _narrate(names, np.asarray([aggregated[n] for n in names]), locale)
    except Exception:
        logger.exception("Foundational SHAP explanation failed")
        return None


def explain_personalized(
    artifact: N1Artifact, raw_features: np.ndarray, locale: str = "en"
) -> ExplanationResult | None:
    """Explain the High-risk output of the personalized model."""
    import shap

    from runsafe.ml.n1 import rest_day_features

    try:
        user_input = artifact.scale(raw_features.reshape(1, -1))
        background = artifact.scale(
            np.asarray(rest_day_features(), dtype=np.float64).reshape(1, -1)
        )

        artifact.model.eval()  # disable dropout randomness
        shap_output: object
        try:
            shap_output = shap.DeepExplainer(artifact.model, background).shap_values(user_input)
        except Exception:
            logger.warning("DeepExplainer failed; falling back to GradientExplainer")
            # shap's annotation predates torch support; tensors are required
            # for torch models at runtime
            gradient_explainer: object = shap.GradientExplainer(
                artifact.model,
                background,  # type: ignore[arg-type]
            )
            shap_output = gradient_explainer.shap_values(user_input)  # type: ignore[attr-defined]

        attributions = _class_attributions(shap_output, RiskLevel.HIGH.class_index)
        return _narrate(list(N1_FEATURE_NAMES), attributions, locale)
    except Exception:
        logger.exception("Personalized SHAP explanation failed")
        return None
