
import numpy as np
import pytest

from scipy.sparse import csr_matrix

from src.recommendation.collaborative_filtering import (
    UserBasedCollaborativeFiltering
)


@pytest.fixture
def sample_matrix():

    # Rows = users, columns = movies.
    return csr_matrix([
        [5, 4, 0, 0],
        [5, 4, 3, 0],
        [1, 2, 0, 5]
    ], dtype=np.float32)


@pytest.fixture
def fitted_model(sample_matrix):

    model = UserBasedCollaborativeFiltering(
        k_neighbors=2
    )

    return model.fit(sample_matrix)


def test_predict_unseen_movie(fitted_model):

    prediction = fitted_model.predict_rating(
        user_idx=0,
        movie_idx=2
    )

    assert prediction is not None
    assert 1 <= prediction <= 5


def test_prediction_returns_none_for_watched_movie(
    fitted_model
):

    prediction = fitted_model.predict_rating(
        user_idx=0,
        movie_idx=0
    )

    assert prediction is None


def test_recommendations_exclude_watched_movies(
    fitted_model
):

    recommendations = fitted_model.recommend(
        user_idx=0,
        top_n=5
    )

    watched_movies = {0, 1}

    recommended_movies = {
        movie_idx
        for movie_idx, _ in recommendations
    }

    assert watched_movies.isdisjoint(
        recommended_movies
    )


def test_recommendations_are_sorted(fitted_model):

    recommendations = fitted_model.recommend(
        user_idx=0,
        top_n=5
    )

    scores = [
        score
        for _, score in recommendations
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )


def test_prediction_is_within_rating_range(fitted_model):

    prediction = fitted_model.predict_rating(
        user_idx=0,
        movie_idx=2
    )

    assert 1 <= prediction <= 5


def test_invalid_top_n(fitted_model):

    with pytest.raises(ValueError):
        fitted_model.recommend(
            user_idx=0,
            top_n=0
        )


def test_invalid_user_index(fitted_model):

    with pytest.raises(IndexError):
        fitted_model.recommend(
            user_idx=100
        )


def test_model_requires_fit():

    model = UserBasedCollaborativeFiltering()

    with pytest.raises(RuntimeError):
        model.predict_rating(0, 1)
