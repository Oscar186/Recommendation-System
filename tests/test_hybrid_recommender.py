
import numpy as np
import pandas as pd
import pytest

from scipy.sparse import csr_matrix

from types import SimpleNamespace

from src.recommendation.hybrid_recommender import (
    HybridRecommender
)


class MockContentModel:

    def __init__(self, movies):

        self.recommender = SimpleNamespace(
            movies=movies
        )

    def recommend_for_user(
        self,
        ratings,
        user_id,
        top_n,
        neutral_rating,
        exclude_movie_ids
    ):

        results = pd.DataFrame({
            "movieId": [2, 3],
            "title": ["Movie 2", "Movie 3"],
            "similarity": [0.9, 0.5]
        })

        return results[
            ~results["movieId"].isin(exclude_movie_ids)
        ].head(top_n)


class MockCollaborativeModel:

    def recommend(self, user_idx, top_n):

        return [
            (2, 4.5),
            (3, 3.8)
        ][:top_n]


class MockPopularityModel:

    def recommend(self, top_n=10, exclude_movie_ids=None):

        results = pd.DataFrame({
            "movieId": [2, 4, 5],
            "title": ["Movie 2", "Movie 4", "Movie 5"],
            "popularity_score": [4.4, 4.2, 3.9]
        })

        if exclude_movie_ids is not None:
            results = results[
                ~results["movieId"].isin(exclude_movie_ids)
            ]

        return results.head(top_n)


@pytest.fixture
def fitted_hybrid():

    movies = pd.DataFrame({
        "movieId": [1, 2, 3, 4, 5],
        "title": [
            "Movie 1",
            "Movie 2",
            "Movie 3",
            "Movie 4",
            "Movie 5"
        ]
    })

    pipeline = SimpleNamespace(
        is_fitted=True,

        content_model=MockContentModel(movies),

        collaborative_model=MockCollaborativeModel(),

        popularity_model=MockPopularityModel(),

        train_ratings=pd.DataFrame({
            "userId": [100],
            "movieId": [1],
            "rating": [5.0]
        }),

        interaction_matrix=csr_matrix(
            np.array([[5.0, 0, 0, 0, 0]])
        ),

        user_to_index={
            100: 0
        },

        index_to_movie={
            0: 1,
            1: 2,
            2: 3,
            3: 4,
            4: 5
        }
    )

    return HybridRecommender(pipeline)


def test_hybrid_recommendations_are_generated(
    fitted_hybrid
):

    result = fitted_hybrid.recommend_for_user(
        user_id=100,
        top_n=3
    )

    assert not result.empty

    assert len(result) == 3

    assert result["source"].eq("hybrid").all()


def test_hybrid_output_schema(fitted_hybrid):

    result = fitted_hybrid.recommend_for_user(
        user_id=100,
        top_n=3
    )

    assert result.columns.tolist() == (
        HybridRecommender.OUTPUT_COLUMNS
    )


def test_watched_movies_are_excluded(fitted_hybrid):

    result = fitted_hybrid.recommend_for_user(
        user_id=100,
        top_n=5
    )

    assert 1 not in result["movieId"].values


def test_hybrid_scores_are_between_zero_and_one(
    fitted_hybrid
):

    result = fitted_hybrid.recommend_for_user(
        user_id=100,
        top_n=5
    )

    assert result["score"].between(0, 1).all()


def test_hybrid_recommendations_are_sorted(
    fitted_hybrid
):

    result = fitted_hybrid.recommend_for_user(
        user_id=100,
        top_n=5
    )

    scores = result["score"].tolist()

    assert scores == sorted(scores, reverse=True)


def test_all_three_models_contribute(
    fitted_hybrid
):

    result = fitted_hybrid.recommend_for_user(
        user_id=100,
        top_n=5
    )

    assert result["content_score"].max() == 1.0

    assert result["collaborative_score"].max() == 1.0

    assert result["popularity_score"].max() == 1.0


def test_unknown_user_gets_popularity_fallback(
    fitted_hybrid
):

    result = fitted_hybrid.recommend_for_user(
        user_id=999,
        top_n=3
    )

    assert not result.empty

    assert result["source"].eq(
        "popularity_fallback"
    ).all()


def test_invalid_top_n_is_rejected(fitted_hybrid):

    with pytest.raises(ValueError):

        fitted_hybrid.recommend_for_user(
            user_id=100,
            top_n=0
        )


def test_boolean_top_n_is_rejected(fitted_hybrid):

    with pytest.raises(TypeError):

        fitted_hybrid.recommend_for_user(
            user_id=100,
            top_n=True
        )


def test_invalid_weights_are_rejected():

    pipeline = SimpleNamespace(is_fitted=True)

    with pytest.raises(ValueError):

        HybridRecommender(
            pipeline,
            weights={
                "content": 0.5,
                "collaborative": 0.5,
                "popularity": 0.5
            }
        )


def test_negative_weights_are_rejected():

    pipeline = SimpleNamespace(is_fitted=True)

    with pytest.raises(ValueError):

        HybridRecommender(
            pipeline,
            weights={
                "content": -0.1,
                "collaborative": 0.8,
                "popularity": 0.3
            }
        )


def test_unfitted_pipeline_is_rejected():

    pipeline = SimpleNamespace(is_fitted=False)

    with pytest.raises(RuntimeError):

        HybridRecommender(pipeline)
