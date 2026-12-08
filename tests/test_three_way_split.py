
import pandas as pd
import pytest

from src.features.train_test_split import (
    TemporalTrainTestSplitter,
)


@pytest.fixture
def ratings():
    return pd.DataFrame({
        "userId": [1, 1, 1, 1, 2, 2, 2, 2],
        "movieId": [101, 102, 103, 104, 201, 202, 203, 204],
        "rating": [4, 5, 3, 5, 4, 2, 5, 4],
        "timestamp": [1, 2, 3, 4, 1, 2, 3, 4],
    })


def test_three_way_split_sizes(ratings):
    train, validation, test = (
        TemporalTrainTestSplitter.split_three_way(ratings)
    )

    assert len(train) == 4
    assert len(validation) == 2
    assert len(test) == 2


def test_latest_interaction_goes_to_test(ratings):
    _, _, test = TemporalTrainTestSplitter.split_three_way(ratings)

    assert set(test["movieId"]) == {104, 204}


def test_second_latest_goes_to_validation(ratings):
    _, validation, _ = (
        TemporalTrainTestSplitter.split_three_way(ratings)
    )

    assert set(validation["movieId"]) == {103, 203}


def test_no_user_overlap_missing(ratings):
    train, validation, test = (
        TemporalTrainTestSplitter.split_three_way(ratings)
    )

    for user_id in ratings["userId"].unique():
        assert len(train[train.userId == user_id]) == 2
        assert len(validation[validation.userId == user_id]) == 1
        assert len(test[test.userId == user_id]) == 1


def test_requires_three_interactions(ratings):
    # Reduce User 2 to only two interactions.
    ratings = ratings[
        ~(
            (ratings["userId"] == 2)
            & (ratings["movieId"].isin([203, 204]))
        )
    ]

    with pytest.raises(
        ValueError,
        match="at least 3 interactions"
    ):
        TemporalTrainTestSplitter.split_three_way(ratings)


def test_original_split_still_works(ratings):
    train, test = TemporalTrainTestSplitter.split(ratings)

    assert len(train) == 6
    assert len(test) == 2
