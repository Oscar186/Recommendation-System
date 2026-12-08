
import pytest

from src.recommendation.training_pipeline import (
    RecommendationTrainingPipeline
)

from src.evaluation.baseline_evaluator import (
    BaselineEvaluator
)


def test_baseline_evaluator_requires_fitted_pipeline():

    evaluator = BaselineEvaluator()

    pipeline = RecommendationTrainingPipeline()

    with pytest.raises(RuntimeError):
        evaluator.evaluate(pipeline)


def test_baseline_evaluator_returns_all_models(
    datasets
):

    pipeline = RecommendationTrainingPipeline(
        k_neighbors=2,
        min_ratings=1
    )

    pipeline.fit(datasets)

    evaluator = BaselineEvaluator(k=2)

    results = evaluator.evaluate(pipeline)

    assert set(results.keys()) == {
        "content_based",
        "collaborative",
        "popularity",
        "hybrid"
    }
    # assert set(results.keys()) == expected_models


def test_hybrid_returns_all_metrics(datasets):

    pipeline = RecommendationTrainingPipeline(
        k_neighbors=2,
        min_ratings=1
    )
    pipeline.fit(datasets)

    evaluator = BaselineEvaluator(k=2)
    results = evaluator.evaluate(pipeline)

    hybrid = results["hybrid"]

    assert "precision@2" in hybrid
    assert "recall@2" in hybrid
    assert "ndcg@2" in hybrid
    assert "catalog_coverage" in hybrid
    assert "relevant_hits" in hybrid
    assert hybrid["users_evaluated"] == len(
        pipeline.validation_ratings["userId"].unique()
    )


def test_baseline_recommendations_exclude_watched_movies(
    datasets
):

    pipeline = RecommendationTrainingPipeline(
        k_neighbors=2,
        min_ratings=1
    )

    pipeline.fit(datasets)

    evaluator = BaselineEvaluator(k=2)

    users = pipeline.validation_ratings[
        "userId"
    ].unique().tolist()

    content = evaluator._evaluate_content(
        pipeline,
        users
    )

    popularity = evaluator._evaluate_popularity(
        pipeline,
        users
    )

    for user_id in users:

        watched = set(
            pipeline.train_ratings.loc[
                pipeline.train_ratings["userId"] == user_id,
                "movieId"
            ]
        )

        assert watched.isdisjoint(content[user_id])
        assert watched.isdisjoint(popularity[user_id])
