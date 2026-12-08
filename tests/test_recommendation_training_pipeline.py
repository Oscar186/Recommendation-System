
import pandas as pd
import pytest

from src.recommendation.training_pipeline import (
    RecommendationTrainingPipeline
)


@pytest.fixture
def sample_datasets():

    ratings = pd.DataFrame({
        "userId": [
            1, 1, 1,
            2, 2, 2,
            3, 3, 3
        ],
        "movieId": [
            10, 20, 30,
            10, 20, 40,
            10, 30, 40
        ],
        "rating": [
            5.0, 4.0, 3.0,
            4.0, 5.0, 3.0,
            5.0, 4.0, 3.0
        ],
        "timestamp": [
            100, 200, 300,
            110, 210, 310,
            120, 220, 320
        ]
    })

    movies = pd.DataFrame({
        "movieId": [10, 20, 30, 40, 50],
        "title": [
            "Action Movie",
            "Comedy Movie",
            "Drama Movie",
            "Adventure Movie",
            "Science Fiction Movie"
        ],
        "genres": [
            "Action|Adventure",
            "Comedy",
            "Drama",
            "Adventure|Fantasy",
            "Sci-Fi"
        ]
    })

    tags = pd.DataFrame({
        "movieId": [10, 20, 30, 40],
        "tag": [
            "hero",
            "funny",
            "emotional",
            "journey"
        ]
    })

    return {
        "ratings": ratings,
        "movies": movies,
        "tags": tags
    }


def test_training_pipeline_fits_all_models(sample_datasets):

    pipeline = RecommendationTrainingPipeline(
        k_neighbors=2,
        min_ratings=1
    )

    pipeline.fit(sample_datasets)

    assert pipeline.is_fitted

    assert pipeline.collaborative_model is not None
    assert pipeline.popularity_model is not None
    assert pipeline.content_model is not None


def test_test_ratings_are_not_used_for_matrix(sample_datasets):

    pipeline = RecommendationTrainingPipeline(
        k_neighbors=2,
        min_ratings=1
    )

    pipeline.fit(sample_datasets)

    assert (
        pipeline.interaction_matrix.nnz
        == len(pipeline.train_ratings)
    )

    assert (
        len(pipeline.train_ratings)
        + len(pipeline.validation_ratings)
        + len(pipeline.test_ratings)
        == len(sample_datasets["ratings"])
    )

def test_full_movie_catalog_is_preserved(sample_datasets):

    pipeline = RecommendationTrainingPipeline(
        k_neighbors=2,
        min_ratings=1
    )

    pipeline.fit(sample_datasets)

    assert pipeline.interaction_matrix.shape[1] == 5

    assert 50 in pipeline.movie_to_index


def test_original_id_mappings_are_reversible(sample_datasets):

    pipeline = RecommendationTrainingPipeline(
        k_neighbors=2,
        min_ratings=1
    )

    pipeline.fit(sample_datasets)

    for original_id, index in pipeline.user_to_index.items():
        assert pipeline.index_to_user[index] == original_id

    for original_id, index in pipeline.movie_to_index.items():
        assert pipeline.index_to_movie[index] == original_id


def test_get_artifacts_requires_fitted_pipeline():

    pipeline = RecommendationTrainingPipeline()

    with pytest.raises(RuntimeError):
        pipeline.get_artifacts()


def test_missing_ratings_dataset_raises_error():

    pipeline = RecommendationTrainingPipeline()

    with pytest.raises(ValueError):
        pipeline.fit({
            "movies": pd.DataFrame({
                "movieId": [1],
                "title": ["Movie"],
                "genres": ["Action"]
            })
        })


def test_validation_ratings_are_available(sample_datasets):

    pipeline = RecommendationTrainingPipeline(
        k_neighbors=2,
        min_ratings=1
    )

    pipeline.fit(sample_datasets)

    assert pipeline.validation_ratings is not None
    assert not pipeline.validation_ratings.empty


def test_validation_and_test_are_not_used_for_matrix(
    sample_datasets
):

    pipeline = RecommendationTrainingPipeline(
        k_neighbors=2,
        min_ratings=1
    )

    pipeline.fit(sample_datasets)

    assert (
        pipeline.interaction_matrix.nnz
        == len(pipeline.train_ratings)
    )

    training_pairs = set(
        zip(
            pipeline.train_ratings.userId,
            pipeline.train_ratings.movieId
        )
    )

    validation_pairs = set(
        zip(
            pipeline.validation_ratings.userId,
            pipeline.validation_ratings.movieId
        )
    )

    test_pairs = set(
        zip(
            pipeline.test_ratings.userId,
            pipeline.test_ratings.movieId
        )
    )

    assert training_pairs.isdisjoint(validation_pairs)
    assert training_pairs.isdisjoint(test_pairs)
    assert validation_pairs.isdisjoint(test_pairs)
