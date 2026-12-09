
import pytest

from src.recommendation.training_pipeline import RecommendationTrainingPipeline
from src.recommendation.model_persistence import ModelPersistence


def test_save_and_load_fitted_pipeline(tmp_path):
    pipeline = RecommendationTrainingPipeline()
    pipeline.is_fitted = True
    pipeline.user_to_index = {1: 0, 2: 1}
    pipeline.movie_to_index = {10: 0, 20: 1}

    artifact_path = tmp_path / "recommendation_pipeline.joblib"

    saved_path = ModelPersistence.save(pipeline, artifact_path)
    loaded_pipeline = ModelPersistence.load(saved_path)

    assert saved_path.exists()
    assert isinstance(loaded_pipeline, RecommendationTrainingPipeline)
    assert loaded_pipeline.is_fitted is True
    assert loaded_pipeline.user_to_index == {1: 0, 2: 1}
    assert loaded_pipeline.movie_to_index == {10: 0, 20: 1}


def test_save_rejects_unfitted_pipeline(tmp_path):
    pipeline = RecommendationTrainingPipeline()

    with pytest.raises(RuntimeError, match="unfitted"):
        ModelPersistence.save(
            pipeline,
            tmp_path / "model.joblib",
        )

def test_load_rejects_missing_artifact(tmp_path):
    artifact_path = tmp_path / "missing.joblib"

    with pytest.raises(FileNotFoundError, match="not found"):
        ModelPersistence.load(artifact_path)


def test_save_rejects_invalid_object(tmp_path):
    with pytest.raises(TypeError, match="RecommendationTrainingPipeline"):
        ModelPersistence.save(
            {"is_fitted": True},
            tmp_path / "model.joblib",
        )
