
import pandas as pd
import pytest

from src.features.train_test_split import TemporalTrainTestSplitter


def test_exactly_one_test_interaction_per_user():

    ratings = pd.DataFrame({
        "userId": [1, 1, 1, 2, 2, 2],
        "movieId": [10, 20, 30, 40, 50, 60],
        "rating": [4, 5, 3, 4, 2, 5],
        "timestamp": [100, 200, 200, 100, 200, 200]
    })

    train, test = TemporalTrainTestSplitter.split(ratings)

    assert len(test) == 2
    assert test["userId"].nunique() == 2

    assert train.groupby("userId").size().eq(2).all()


def test_latest_movie_id_breaks_timestamp_ties():

    ratings = pd.DataFrame({
        "userId": [1, 1, 1],
        "movieId": [10, 20, 30],
        "rating": [4, 5, 3],
        "timestamp": [100, 200, 200]
    })

    train, test = TemporalTrainTestSplitter.split(ratings)

    assert test.iloc[0]["movieId"] == 30
    assert len(train) == 2


def test_single_interaction_user_raises_error():

    ratings = pd.DataFrame({
        "userId": [1, 1, 2],
        "movieId": [10, 20, 30],
        "rating": [4, 5, 3],
        "timestamp": [100, 200, 300]
    })

    with pytest.raises(ValueError):
        TemporalTrainTestSplitter.split(ratings)
