"""Foundational XGBoost risk model: training and serving.

Labels are encoded explicitly via :data:`runsafe.domain.risk.CLASS_ORDER`
(Low=0, Medium=1, High=2) instead of sklearn's alphabetical LabelEncoder,
which silently produced High=0/Low=1/Medium=2 and broke every downstream
consumer that assumed severity order.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from runsafe.domain.risk import CLASS_ORDER, RiskLevel
from runsafe.ml.features import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COLUMN

PIPELINE_FILENAME = "xgboost_pipeline.pkl"
METADATA_FILENAME = "xgboost_metadata.json"


def load_training_frame(engine: object) -> pd.DataFrame:
    """Labelled training rows (users joined to logs) as a feature frame."""
    from sqlalchemy import select

    from runsafe.db.models import DailyLog, User

    stmt = (
        select(
            User.age,
            User.foot_morphology,
            User.medical_history,
            User.average_weekly_mileage,
            DailyLog.previous_week_km,
            DailyLog.trailing_week_km,
            DailyLog.mileage_spike_pct,
            DailyLog.average_rpe,
            DailyLog.max_pain_score,
            DailyLog.injury_risk_level.label(TARGET_COLUMN),
        )
        .join(User, DailyLog.user_id == User.id)
        .where(DailyLog.injury_risk_level.is_not(None))
    )
    return pd.read_sql(stmt, engine)


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(NUMERIC_FEATURES)),
            ("cat", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL_FEATURES)),
        ]
    )
    classifier = XGBClassifier(
        objective="multi:softprob",
        learning_rate=0.05,
        max_depth=5,
        n_estimators=100,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])


def train_foundational_model(df: pd.DataFrame, model_dir: Path) -> dict[str, float | str]:
    """Train from a labelled feature frame and persist artifacts.

    ``df`` must contain ALL_FEATURES plus TARGET_COLUMN with RiskLevel values.
    """
    df = df.dropna(subset=["previous_week_km", "mileage_spike_pct", TARGET_COLUMN])
    if len(df) < 100:
        msg = f"Need at least 100 labelled rows to train; got {len(df)}"
        raise ValueError(msg)

    x = df[list(ALL_FEATURES)]
    y = np.array([RiskLevel(level).class_index for level in df[TARGET_COLUMN]])

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    y_pred = pipeline.predict(x_test)
    metrics: dict[str, float | str] = {
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "test_f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "n_train_rows": float(len(x_train)),
    }

    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_dir / PIPELINE_FILENAME)

    import sklearn
    import xgboost

    metadata = {
        "objective": "multi:softprob",
        "class_order": [str(level) for level in CLASS_ORDER],
        "features": list(ALL_FEATURES),
        "trained_at": datetime.now(UTC).isoformat(),
        "sklearn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__,
        **metrics,
    }
    (model_dir / METADATA_FILENAME).write_text(json.dumps(metadata, indent=2))
    logger.bind(**metrics).info("Foundational model trained and saved")
    return metrics


@dataclass(frozen=True)
class FoundationalModel:
    """Loaded serving wrapper. Probability columns follow CLASS_ORDER."""

    pipeline: Pipeline
    metadata: dict[str, object]

    @classmethod
    def load(cls, model_dir: Path) -> FoundationalModel:
        pipeline_path = model_dir / PIPELINE_FILENAME
        metadata_path = model_dir / METADATA_FILENAME
        if not pipeline_path.exists():
            raise ModelNotAvailableError(str(pipeline_path))
        metadata: dict[str, object] = {}
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text())
        expected_order = [str(level) for level in CLASS_ORDER]
        if metadata.get("class_order") != expected_order:
            msg = (
                f"Model artifact class order {metadata.get('class_order')} does not match "
                f"{expected_order}; retrain with 'runsafe train'."
            )
            raise ModelNotAvailableError(msg)
        return cls(pipeline=joblib.load(pipeline_path), metadata=metadata)

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.pipeline.predict_proba(frame))

    def predict_level(self, frame: pd.DataFrame) -> RiskLevel:
        probabilities = self.predict_proba(frame)[0]
        return RiskLevel.from_class_index(int(np.argmax(probabilities)))


class ModelNotAvailableError(RuntimeError):
    """Raised when serving is attempted without a (valid) trained artifact."""
