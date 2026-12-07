
import pandas as pd
import pytest

from src.recommendation.content_based.content_based_pipeline import (
    ContentBasedRecommenderPipeline
)


@pytest.fixture
def datasets():

    movies = pd.DataFrame({
        "movieId": [10, 20, 30, 40, 50,60],
        "title": [
            "Action Adventure",
            "Action Hero",
            "Comedy Fun",
            "Adventure Journey",
            "Romance Love",
            "Comedy Sequel"
        ],
        "genres": [
            "Action|Adventure",
            "Action",
            "Comedy",
            "Adventure",
            "Romance",
            "Comedy"
        ]
    })

    return {
        "movies": movies,
        "tags": None
    }


@pytest.fixture
def ratings():

    return pd.DataFrame({
        "userId": [1, 1, 2],
        "movieId": [10, 30, 20],
        "rating": [5.0, 1.0, 4.0]
    })


@pytest.fixture
def fitted_pipeline(datasets):

    pipeline = ContentBasedRecommenderPipeline()

    pipeline.fit(datasets)

    return pipeline


def test_personalized_recommendations_work(
    fitted_pipeline,
    ratings
):

    result = fitted_pipeline.recommend_for_user(
        ratings=ratings,
        user_id=1,
        top_n=3
    )

    assert not result.empty

    assert result.columns.tolist() == [
        "movieId",
        "title",
        "similarity"
    ]


def test_rated_movies_are_excluded(
    fitted_pipeline,
    ratings
):

    result = fitted_pipeline.recommend_for_user(
        ratings=ratings,
        user_id=1,
        top_n=5
    )

    assert 10 not in result["movieId"].values
    assert 30 not in result["movieId"].values


def test_recommendations_are_sorted(
    fitted_pipeline,
    ratings
):

    result = fitted_pipeline.recommend_for_user(
        ratings=ratings,
        user_id=1,
        top_n=5
    )

    scores = result["similarity"].tolist()

    assert scores == sorted(scores, reverse=True)


def test_unknown_user_returns_empty_result(
    fitted_pipeline,
    ratings
):

    result = fitted_pipeline.recommend_for_user(
        ratings=ratings,
        user_id=999,
        top_n=5
    )

    assert result.empty


def test_neutral_ratings_return_empty_result(
    fitted_pipeline
):

    neutral_ratings = pd.DataFrame({
        "userId": [1, 1],
        "movieId": [10, 30],
        "rating": [3.0, 3.0]
    })

    result = fitted_pipeline.recommend_for_user(
        ratings=neutral_ratings,
        user_id=1
    )

    assert result.empty


def test_additional_exclusions_are_respected(
    fitted_pipeline,
    ratings
):

    result = fitted_pipeline.recommend_for_user(
        ratings=ratings,
        user_id=1,
        top_n=5,
        exclude_movie_ids={20}
    )

    assert 20 not in result["movieId"].values


def test_invalid_top_n_is_rejected(
    fitted_pipeline,
    ratings
):

    with pytest.raises(ValueError):
        fitted_pipeline.recommend_for_user(
            ratings=ratings,
            user_id=1,
            top_n=0
        )


def test_boolean_top_n_is_rejected(
    fitted_pipeline,
    ratings
):

    with pytest.raises(TypeError):
        fitted_pipeline.recommend_for_user(
            ratings=ratings,
            user_id=1,
            top_n=True
        )


def test_missing_rating_columns_are_rejected(
    fitted_pipeline
):

    invalid_ratings = pd.DataFrame({
        "userId": [1],
        "movieId": [10]
    })

    with pytest.raises(ValueError):
        fitted_pipeline.recommend_for_user(
            ratings=invalid_ratings,
            user_id=1
        )


def test_pipeline_must_be_fitted():

    pipeline = ContentBasedRecommenderPipeline()

    ratings = pd.DataFrame({
        "userId": [1],
        "movieId": [10],
        "rating": [5.0]
    })

    with pytest.raises(RuntimeError):
        pipeline.recommend_for_user(
            ratings=ratings,
            user_id=1
        )

def test_positive_ratings_favor_matching_content(
    fitted_pipeline
):
    ratings = pd.DataFrame({
        "userId": [1],
        "movieId": [10],
        "rating": [5.0]
    })

    result = fitted_pipeline.recommend_for_user(
        ratings=ratings,
        user_id=1,
        top_n=5
    )

    scores = result.set_index("movieId")["similarity"]

    assert scores[20] > scores[50]
    assert scores[40] > scores[50]

def test_negative_ratings_reduce_matching_content_score(
    fitted_pipeline
):
    ratings = pd.DataFrame({
        "userId": [1],
        "movieId": [30],
        "rating": [1.0]
    })

    result = fitted_pipeline.recommend_for_user(
        ratings=ratings,
        user_id=1,
        top_n=5
    )

    scores = result.set_index("movieId")["similarity"]

    assert scores[60] < scores[50]

def test_unknown_movie_ids_are_ignored(
    fitted_pipeline
):
    ratings = pd.DataFrame({
        "userId": [1, 1],
        "movieId": [10, 99999],
        "rating": [5.0, 4.0]
    })

    result = fitted_pipeline.recommend_for_user(
        ratings=ratings,
        user_id=1,
        top_n=5
    )

    assert not result.empty
    assert 10 not in result["movieId"].values

