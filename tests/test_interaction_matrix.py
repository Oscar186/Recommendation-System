
import pandas as pd
import pytest

from src.features.interaction_matrix import InteractionMatrixBuilder


def sample_ratings():

    return pd.DataFrame({
        "userId": [1, 1, 2, 2],
        "movieId": [10, 20, 10, 30],
        "rating": [5.0, 4.0, 3.0, 4.5]
    })


def test_matrix_shape():

    ratings = sample_ratings()

    matrix, user_map, movie_map = (
        InteractionMatrixBuilder.build(ratings)
    )

    assert matrix.shape == (2, 3)
    assert len(user_map) == 2
    assert len(movie_map) == 3


def test_matrix_values():

    ratings = sample_ratings()

    matrix, user_map, movie_map = (
        InteractionMatrixBuilder.build(ratings)
    )

    user_index = user_map[1]
    movie_index = movie_map[10]

    assert matrix[user_index, movie_index] == 5.0


def test_matrix_sparsity():

    ratings = sample_ratings()

    matrix, _, _ = InteractionMatrixBuilder.build(ratings)

    sparsity = InteractionMatrixBuilder.calculate_sparsity(
        matrix
    )

    assert sparsity == pytest.approx(33.333333, rel=1e-5)


def test_duplicate_interactions():

    ratings = pd.DataFrame({
        "userId": [1, 1],
        "movieId": [10, 10],
        "rating": [5.0, 4.0]
    })

    with pytest.raises(ValueError):
        InteractionMatrixBuilder.build(ratings)


def test_empty_dataset():

    ratings = pd.DataFrame(
        columns=["userId", "movieId", "rating"]
    )

    with pytest.raises(ValueError):
        InteractionMatrixBuilder.build(ratings)
