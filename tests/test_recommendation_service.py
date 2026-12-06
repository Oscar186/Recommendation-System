
import pandas as pd
import pytest

from unittest.mock import Mock

from src.recommendation.recommendation_service import (
    RecommendationService,
)


@pytest.fixture
def mock_pipeline():

    pipeline = Mock()
    pipeline.is_fitted = True

    pipeline.user_to_index = {
        1: 0,
        2: 1,
    }

    pipeline.movie_to_index = {
        10: 0,
        20: 1,
        30: 2,
        40: 3,
        50: 4,
    }

    pipeline.index_to_user = {
        0: 1,
        1: 2,
    }

    pipeline.index_to_movie = {
        0: 10,
        1: 20,
        2: 30,
        3: 40,
        4: 50,
    }

    from scipy.sparse import csr_matrix

    pipeline.interaction_matrix = csr_matrix([
        [5, 4, 0, 0, 0],
        [4, 0, 5, 0, 0],
    ])

    pipeline.content_model = Mock()
    pipeline.popularity_model = Mock()

    pipeline.content_model.recommender.movies = pd.DataFrame({
        "movieId": [10, 20, 30, 40, 50],
        "title": [
            "Movie A",
            "Movie B",
            "Movie C",
            "Movie D",
            "Movie E",
        ],
    })

    pipeline.content_model.recommend.return_value = pd.DataFrame({
        "movieId": [20, 30],
        "title": ["Movie B", "Movie C"],
        "similarity": [0.85, 0.75],
    })

    pipeline.popularity_model.recommend.return_value = pd.DataFrame({
        "movieId": [50, 40],
        "title": ["Movie E", "Movie D"],
        "popularity_score": [4.2, 4.0],
    })

    return pipeline


@pytest.fixture
def service(mock_pipeline, monkeypatch):

    hybrid_model = Mock()

    # Simulate known-user hybrid recommendations.
    hybrid_model.recommend_for_user.return_value = pd.DataFrame({
        "movieId": [30, 40],
        "title": ["Movie C", "Movie D"],
        "score": [0.92, 0.81],
        "source": ["hybrid", "hybrid"],
    })

    # Replace the real engine constructor for service unit tests.
    monkeypatch.setattr(
        "src.recommendation.recommendation_service.HybridRecommender",
        lambda training_pipeline: hybrid_model,
    )

    recommendation_service = RecommendationService(mock_pipeline)

    return recommendation_service


def test_service_requires_fitted_pipeline():

    pipeline = Mock()
    pipeline.is_fitted = False

    with pytest.raises(RuntimeError):
        RecommendationService(pipeline)


def test_known_user_gets_hybrid_recommendations(service):

    result = service.recommend_for_user(
        user_id=1,
        top_n=2,
    )

    assert len(result) == 2
    assert result["movieId"].tolist() == [30, 40]
    assert set(result["source"]) == {"hybrid"}


def test_service_delegates_to_hybrid_engine(service):

    service.recommend_for_user(
        user_id=1,
        top_n=5,
    )

    service.hybrid_model.recommend_for_user.assert_called_once_with(
        user_id=1,
        top_n=5,
    )


def test_unknown_user_gets_popularity_fallback(service):

    service.hybrid_model.recommend_for_user.return_value = pd.DataFrame({
        "movieId": [50, 40],
        "title": ["Movie E", "Movie D"],
        "score": [1.0, 0.8],
        "source": [
            "popularity_fallback",
            "popularity_fallback",
        ],
    })

    result = service.recommend_for_user(
        user_id=999,
        top_n=2,
    )

    assert len(result) == 2
    assert set(result["source"]) == {"popularity_fallback"}

    service.hybrid_model.recommend_for_user.assert_called_once_with(
        user_id=999,
        top_n=2,
    )


def test_watched_movies_are_not_returned(service):

    # User 1 has watched movie IDs 10 and 20.
    result = service.recommend_for_user(
        user_id=1,
        top_n=2,
    )

    assert 10 not in result["movieId"].values
    assert 20 not in result["movieId"].values


def test_empty_hybrid_result_returns_empty_dataframe(service):

    service.hybrid_model.recommend_for_user.return_value = pd.DataFrame(
        columns=[
            "movieId",
            "title",
            "score",
            "source",
        ]
    )

    result = service.recommend_for_user(
        user_id=1,
        top_n=5,
    )

    assert result.empty
    assert result.columns.tolist() == [
        "movieId",
        "title",
        "score",
        "source",
    ]


def test_similar_movie_recommendations(service):

    result = service.recommend_similar_movies(
        movie_id=10,
        top_n=2,
    )

    assert len(result) == 2
    assert result["movieId"].tolist() == [20, 30]
    assert set(result["source"]) == {"content_based"}


def test_general_popular_recommendations(service):

    result = service.recommend_popular(top_n=2)

    assert len(result) == 2
    assert set(result["source"]) == {"popularity"}


def test_invalid_top_n(service):

    with pytest.raises(ValueError):
        service.recommend_for_user(1, top_n=0)


def test_boolean_top_n_is_rejected(service):

    with pytest.raises(TypeError):
        service.recommend_for_user(1, top_n=True)


def test_output_schema(service):

    result = service.recommend_for_user(
        user_id=1,
        top_n=2,
    )

    assert result.columns.tolist() == [
        "movieId",
        "title",
        "score",
        "source",
    ]
