
import pandas as pd
import pytest

from src.evaluation.evaluator import RecommendationEvaluator


@pytest.fixture
def test_data():
    return pd.DataFrame({
        "userId": [1, 1, 2, 2, 3],
        "movieId": [101, 102, 201, 202, 301],
        "rating": [5.0, 2.0, 4.0, 5.0, 3.0],
    })


def test_evaluator_basic(test_data):
    recommendations = {
        1: [101, 103, 104],
        2: [201, 202, 203],
        3: [301, 302, 303],
    }

    evaluator = RecommendationEvaluator(k=3)
    result = evaluator.evaluate(recommendations, test_data)

    assert result["users_evaluated"] == 3
    assert result["users_with_relevant_items"] == 2
    assert result["precision@3"] == pytest.approx(1 / 3)
    assert result["recall@3"] == pytest.approx(1.0)


def test_missing_user_recommendations(test_data):
    evaluator = RecommendationEvaluator(k=3)

    result = evaluator.evaluate(
        {1: [101]},
        test_data,
    )

    assert result["users_evaluated"] == 3
    assert result["precision@3"] == pytest.approx(1 / 9)


def test_empty_test_data():
    evaluator = RecommendationEvaluator()

    with pytest.raises(ValueError):
        evaluator.evaluate({}, pd.DataFrame())


def test_missing_columns():
    evaluator = RecommendationEvaluator()

    data = pd.DataFrame({
        "userId": [1],
        "rating": [5.0],
    })

    with pytest.raises(ValueError):
        evaluator.evaluate({}, data)


def test_duplicate_interactions():
    evaluator = RecommendationEvaluator()

    data = pd.DataFrame({
        "userId": [1, 1],
        "movieId": [101, 101],
        "rating": [5.0, 4.0],
    })

    with pytest.raises(ValueError):
        evaluator.evaluate({}, data)


def test_invalid_k():
    with pytest.raises(ValueError):
        RecommendationEvaluator(k=0)


def test_null_test_interactions():
    evaluator = RecommendationEvaluator()

    data = pd.DataFrame({
        "userId": [1],
        "movieId": [None],
        "rating": [5.0],
    })

    with pytest.raises(ValueError):
        evaluator.evaluate({}, data)
