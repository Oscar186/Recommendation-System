
import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.recommendation.training_pipeline import (
    RecommendationTrainingPipeline,
)


@pytest.fixture
def api_client(sample_datasets):

    pipeline = RecommendationTrainingPipeline(
        min_ratings=1,
    )

    pipeline.fit(sample_datasets)

    application = create_app(
        pipeline=pipeline,
    )

    with TestClient(application) as client:
        yield client


def test_root_endpoint(api_client):

    response = api_client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == (
        "Movie Recommendation API"
    )


def test_health_endpoint(api_client):

    response = api_client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "model_loaded": True,
    }


def test_user_recommendations(api_client):

    response = api_client.get(
        "/recommendations/user/1",
        params={"top_n": 5},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["request_type"] == "user"
    assert isinstance(data["recommendations"], list)
    assert data["count"] == len(data["recommendations"])


def test_unknown_user_uses_fallback(api_client):

    response = api_client.get(
        "/recommendations/user/999",
    )

    assert response.status_code == 200
    assert response.json()["request_type"] == "user"


def test_similar_movie_recommendations(api_client):

    response = api_client.get(
        "/recommendations/movie/10",
        params={"top_n": 5},
    )

    assert response.status_code == 200
    assert response.json()["request_type"] == "similar_movies"


def test_unknown_movie_returns_404(api_client):

    response = api_client.get(
        "/recommendations/movie/999",
    )

    assert response.status_code == 404


def test_popular_recommendations(api_client):

    response = api_client.get(
        "/recommendations/popular",
        params={"top_n": 5},
    )

    assert response.status_code == 200
    assert response.json()["request_type"] == "popular"


@pytest.mark.parametrize(
    "top_n",
    [0, -1, 101],
)
def test_invalid_top_n_returns_422(api_client, top_n):

    response = api_client.get(
        "/recommendations/popular",
        params={"top_n": top_n},
    )

    assert response.status_code == 422

def test_liveness_endpoint(api_client):

    response = api_client.get("/live")

    assert response.status_code == 200
    assert response.json() == {
        "status": "alive",
    }


def test_readiness_endpoint(api_client):

    response = api_client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "model_loaded": True,
    }


@pytest.mark.parametrize(
    "endpoint",
    [
        "/recommendations/user/0",
        "/recommendations/user/-1",
        "/recommendations/movie/0",
        "/recommendations/movie/-1",
    ],
)
def test_non_positive_ids_return_422(api_client, endpoint):

    response = api_client.get(endpoint)

    assert response.status_code == 422