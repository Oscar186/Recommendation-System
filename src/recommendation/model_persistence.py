
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import joblib

if TYPE_CHECKING:
    from src.recommendation.training_pipeline import RecommendationTrainingPipeline


class ModelPersistence:
    """Save and load a fitted recommendation training pipeline."""

    DEFAULT_PATH = Path("models/recommendation_pipeline.joblib")

    @staticmethod
    def _validate_pipeline(training_pipeline):
        from src.recommendation.training_pipeline import (
            RecommendationTrainingPipeline,
        )

        if not isinstance(
            training_pipeline,
            RecommendationTrainingPipeline,
        ):
            raise TypeError(
                "Object must be a RecommendationTrainingPipeline."
            )

    @staticmethod
    def save(
        training_pipeline: RecommendationTrainingPipeline,
        path=None,
    ):
        ModelPersistence._validate_pipeline(training_pipeline)

        if not training_pipeline.is_fitted:
            raise RuntimeError(
                "Cannot save an unfitted recommendation pipeline."
            )

        artifact_path = (
            Path(path) if path else ModelPersistence.DEFAULT_PATH
        )

        artifact_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        joblib.dump(training_pipeline, artifact_path)

        return artifact_path

    @staticmethod
    def load(path=None) -> RecommendationTrainingPipeline:
        artifact_path = (
            Path(path) if path else ModelPersistence.DEFAULT_PATH
        )

        if not artifact_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {artifact_path}"
            )

        training_pipeline = joblib.load(artifact_path)

        ModelPersistence._validate_pipeline(training_pipeline)

        if not training_pipeline.is_fitted:
            raise RuntimeError(
                "Loaded recommendation pipeline is not fitted."
            )

        return training_pipeline
