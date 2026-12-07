
import pandas as pd
import pytest

from unittest.mock import Mock
from scipy.sparse import csr_matrix

from src.recommendation.hybrid_recommender import (
    HybridRecommender,
)


@pytest.fixture
def hybrid_pipeline():

    pipeline = Mock()
    pipeline.is_fitted = True

    pipeline.user_to_index = {1: 0}
    pipeline.index_to_movie = {0: 10, 1: 20, 2: 30}

    pipeline.interaction_matrix = csr_matrix([
        [5, 0, 0],
    ])

    pipeline.train_ratings = pd.DataFrame(
        columns=["userId", "movieId", "rating"]
    )

    pipeline.content_model = Mock()
    pipeline.collaborative_model = Mock()
    pipeline.popularity_model = Mock()

    pipeline.content_model.recommender.movies = pd.DataFrame({
        "movieId": [10, 20, 30],
        "title": ["Movie A", "Movie B", "Movie C"],
    })

    pipeline.popularity_model.recommend.return_value = pd.DataFrame({
        "movieId": [20, 30],
        "title": ["Movie B", "Movie C"],
        "popularity_score": [4.5, 4.0],
    })

    return pipeline


@pytest.fixture
def hybrid_model(hybrid_pipeline):

    return HybridRecommender(hybrid_pipeline)


# --------------------------------------------------
# HISTORY-BASED WEIGHT SELECTION
# --------------------------------------------------

def test_one_rating_uses_limited_history_weights(hybrid_model):

    weights = hybrid_model._get_weights_for_history(1)

    assert weights == hybrid_model.limited_history_weights


def test_nine_ratings_uses_limited_history_weights(hybrid_model):

    weights = hybrid_model._get_weights_for_history(9)

    assert weights == hybrid_model.limited_history_weights


def test_ten_ratings_uses_strong_history_weights(hybrid_model):

    weights = hybrid_model._get_weights_for_history(10)

    assert weights == hybrid_model.strong_history_weights


def test_twenty_plus_ratings_uses_strong_history_weights(
    hybrid_model
):

    weights = hybrid_model._get_weights_for_history(25)

    assert weights == hybrid_model.strong_history_weights


# --------------------------------------------------
# CUSTOM HISTORY THRESHOLD
# --------------------------------------------------

def test_custom_history_threshold_is_respected(hybrid_pipeline):

    model = HybridRecommender(
        training_pipeline=hybrid_pipeline,
        min_history_for_strong_personalization=5,
    )

    assert (
        model._get_weights_for_history(4)
        == model.limited_history_weights
    )

    assert (
        model._get_weights_for_history(5)
        == model.strong_history_weights
    )


# --------------------------------------------------
# COLD-START / ZERO HISTORY
# --------------------------------------------------

def test_zero_history_uses_popularity_fallback(
    hybrid_model,
    hybrid_pipeline,
):

    result = hybrid_model.recommend_for_user(
        user_id=1,
        top_n=2,
    )

    assert len(result) == 2

    assert set(result["source"]) == {
        "popularity_fallback"
    }

    assert result["movieId"].tolist() == [20, 30]

    hybrid_pipeline.popularity_model.recommend.assert_called_once_with(
        top_n=2
    )


def test_unknown_user_uses_popularity_fallback(
    hybrid_model,
    hybrid_pipeline,
):

    result = hybrid_model.recommend_for_user(
        user_id=999,
        top_n=2,
    )

    assert len(result) == 2

    assert set(result["source"]) == {
        "popularity_fallback"
    }
