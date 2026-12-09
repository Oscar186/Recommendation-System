
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.dependencies import get_recommendation_service
from src.api.main import create_app
from src.recommendation.training_pipeline import (
    RecommendationTrainingPipeline,
)


@pytest.fixture
def api_client(sample_datasets):
    """Create an API client with a fitted recommendation pipeline."""

    pipeline = RecommendationTrainingPipeline(
        min_ratings=1,
    )
    pipeline.fit(sample_datasets)

    application = create_app(pipeline=pipeline)

    with TestClient(application) as client:
        yield client


def assert_recommendation_response(data, expected_request_type):
    """Validate the common recommendation response contract."""

    assert data["request_type"] == expected_request_type
    assert isinstance(data["count"], int)
    assert data["count"] >= 0

    recommendations = data["recommendations"]

    assert isinstance(recommendations, list)
    assert data["count"] == len(recommendations)

    for item in recommendations:
        assert isinstance(item["movieId"], int)
        assert isinstance(item["title"], str)
        assert isinstance(item["score"], (int, float))
        assert isinstance(item["source"], str)


def test_user_endpoint_response_schema(api_client):
    response = api_client.get(
        "/recommendations/user/1",
        params={"top_n": 5},
    )

    assert response.status_code == 200

    data = response.json()
    assert_recommendation_response(data, "user")

    assert data["count"] <= 5

    for item in data["recommendations"]:
        assert item["source"] in {
            "hybrid",
            "popularity_fallback",
        }


def test_unknown_user_returns_popularity_fallback(api_client):
    response = api_client.get(
        "/recommendations/user/999",
        params={"top_n": 5},
    )

    assert response.status_code == 200

    data = response.json()
    assert_recommendation_response(data, "user")

    for item in data["recommendations"]:
        assert item["source"] == "popularity_fallback"


def test_similar_movies_endpoint_response_schema(api_client):
    response = api_client.get(
        "/recommendations/movie/10",
        params={"top_n": 3},
    )

    assert response.status_code == 200

    data = response.json()
    assert_recommendation_response(data, "similar_movies")

    assert data["count"] <= 3

    for item in data["recommendations"]:
        assert item["source"] == "content_based"


def test_popular_endpoint_response_schema(api_client):
    response = api_client.get(
        "/recommendations/popular",
        params={"top_n": 5},
    )

    assert response.status_code == 200

    data = response.json()
    assert_recommendation_response(data, "popular")

    assert data["count"] <= 5

    for item in data["recommendations"]:
        assert item["source"] == "popularity"


@pytest.mark.parametrize(
    "endpoint",
    [
        "/recommendations/user/not-an-integer",
        "/recommendations/movie/not-an-integer",
    ],
)
def test_invalid_path_id_returns_422(api_client, endpoint):
    response = api_client.get(endpoint)

    assert response.status_code == 422


def test_empty_popular_recommendations_return_valid_response(api_client):
    """The API should return a valid empty response, not an error."""

    class EmptyRecommendationService:
        @staticmethod
        def recommend_popular(top_n=10):
            return pd.DataFrame(
                columns=[
                    "movieId",
                    "title",
                    "score",
                    "source",
                ]
            )

    api_client.app.dependency_overrides[
        get_recommendation_service
    ] = lambda: EmptyRecommendationService()

    try:
        response = api_client.get("/recommendations/popular")

        assert response.status_code == 200

        data = response.json()

        assert data == {
            "request_type": "popular",
            "count": 0,
            "recommendations": [],
        }

    finally:
        api_client.app.dependency_overrides.pop(
            get_recommendation_service,
            None,
        )
