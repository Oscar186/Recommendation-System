
import pandas as pd
import pytest

from src.recommendation.popularity_recommender import (
    PopularityRecommender
)


@pytest.fixture
def sample_data():

    ratings = pd.DataFrame({
        "userId": [1, 2, 3, 4, 5, 6, 7, 8],
        "movieId": [101, 101, 101, 101, 102, 102, 103, 103],
        "rating": [5, 5, 4, 5, 5, 5, 3, 3]
    })

    movies = pd.DataFrame({
        "movieId": [101, 102, 103, 104],
        "title": [
            "Movie A",
            "Movie B",
            "Movie C",
            "Movie D"
        ]
    })

    return ratings, movies


@pytest.fixture
def fitted_model(sample_data):

    ratings, movies = sample_data

    model = PopularityRecommender(
        min_ratings=2
    )

    return model.fit(ratings, movies)


def test_model_fit(fitted_model):

    assert fitted_model.is_fitted
    assert fitted_model.global_mean is not None


def test_popularity_score_exists(fitted_model):

    assert "popularity_score" in (
        fitted_model.popularity_scores.columns
    )


def test_recommendations_are_sorted(fitted_model):

    recommendations = fitted_model.recommend(top_n=3)

    scores = recommendations[
        "popularity_score"
    ].tolist()

    assert scores == sorted(scores, reverse=True)


def test_unrated_movies_are_excluded(fitted_model):

    recommendations = fitted_model.recommend(top_n=10)

    assert 104 not in recommendations["movieId"].values


def test_exclude_movies(fitted_model):

    recommendations = fitted_model.recommend(
        top_n=10,
        exclude_movie_ids={101}
    )

    assert 101 not in recommendations["movieId"].values


def test_top_n_limit(fitted_model):

    recommendations = fitted_model.recommend(top_n=2)

    assert len(recommendations) == 2


def test_model_requires_fit():

    model = PopularityRecommender()

    with pytest.raises(RuntimeError):
        model.recommend()


def test_invalid_top_n(fitted_model):

    with pytest.raises(ValueError):
        fitted_model.recommend(top_n=0)


def test_empty_ratings(sample_data):

    _, movies = sample_data

    model = PopularityRecommender()

    with pytest.raises(ValueError):
        model.fit(
            pd.DataFrame(columns=["movieId", "rating"]),
            movies
        )


def test_missing_columns(sample_data):

    ratings, movies = sample_data

    model = PopularityRecommender()

    with pytest.raises(ValueError):
        model.fit(
            ratings.drop(columns=["rating"]),
            movies
        )
