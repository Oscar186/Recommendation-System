
import pandas as pd

from src.recommendation.training_pipeline import (
    RecommendationTrainingPipeline,
)
from src.recommendation.recommendation_service import (
    RecommendationService,
)
from src.recommendation.model_persistence import ModelPersistence


def test_end_to_end_recommendation_smoke(datasets, tmp_path):

    pipeline = RecommendationTrainingPipeline()
    pipeline.fit(datasets)

    assert pipeline.is_fitted
    assert pipeline.collaborative_model is not None
    assert pipeline.popularity_model is not None
    assert pipeline.content_model is not None

    service = RecommendationService(pipeline)

    user_id = next(iter(pipeline.user_to_index))

    recommendations_before = service.recommend_for_user(
        user_id=user_id,
        top_n=5,
    )

    expected_columns = [
        "movieId",
        "title",
        "score",
        "source",
    ]

    assert isinstance(recommendations_before, pd.DataFrame)
    assert list(recommendations_before.columns) == expected_columns

    artifact_path = (
        tmp_path / "recommendation_pipeline.joblib"
    )

    saved_path = ModelPersistence.save(
        pipeline,
        artifact_path,
    )

    assert saved_path.exists()

    loaded_pipeline = ModelPersistence.load(saved_path)

    assert loaded_pipeline.is_fitted

    loaded_service = RecommendationService(
        loaded_pipeline
    )

    recommendations_after = loaded_service.recommend_for_user(
        user_id=user_id,
        top_n=5,
    )

    pd.testing.assert_frame_equal(
        recommendations_before,
        recommendations_after,
        check_exact=True,
    )
