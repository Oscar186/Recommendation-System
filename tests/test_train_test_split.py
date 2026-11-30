
import pandas as pd
import pytest

from src.features.train_test_split import TemporalTrainTestSplitter


def sample_ratings():

    return pd.DataFrame({
        "userId": [1, 1, 1, 2, 2, 2],
        "movieId": [10, 20, 30, 10, 40, 50],
        "rating": [5.0, 4.0, 3.0, 4.0, 5.0, 3.5],
        "timestamp": [100, 200, 300, 150, 250, 350]
    })


def test_split_sizes():

    ratings = sample_ratings()

    train, test = TemporalTrainTestSplitter.split(ratings)

    assert len(train) == 4
    assert len(test) == 2


def test_latest_interaction_in_test():

    ratings = sample_ratings()

    train, test = TemporalTrainTestSplitter.split(ratings)

    assert set(test["movieId"]) == {30, 50}


def test_no_temporal_leakage():

    ratings = sample_ratings()

    train, test = TemporalTrainTestSplitter.split(ratings)

    train_latest = train.groupby("userId")["timestamp"].max()
    test_latest = test.groupby("userId")["timestamp"].min()

    assert (train_latest < test_latest).all()


def test_every_user_in_both_sets():

    ratings = sample_ratings()

    train, test = TemporalTrainTestSplitter.split(ratings)

    assert set(train["userId"]) == set(ratings["userId"])
    assert set(test["userId"]) == set(ratings["userId"])


def test_single_interaction_user():

    ratings = pd.DataFrame({
        "userId": [1, 2],
        "movieId": [10, 20],
        "rating": [5.0, 4.0],
        "timestamp": [100, 200]
    })

    with pytest.raises(ValueError):
        TemporalTrainTestSplitter.split(ratings)
