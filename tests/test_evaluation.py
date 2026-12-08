
import pytest

from src.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
)


def test_precision_at_k():
    recommended = [1, 2, 3, 4, 5]
    relevant = {1, 3, 5}

    assert precision_at_k(recommended, relevant, 5) == 0.6


def test_recall_at_k():
    recommended = [1, 2, 3, 4, 5]
    relevant = {1, 3, 5, 6}

    assert recall_at_k(recommended, relevant, 5) == 0.75


def test_ndcg_at_k_perfect_ranking():
    recommended = [1, 2, 3]

    relevance = {
        1: 5,
        2: 4,
        3: 3,
    }

    assert ndcg_at_k(recommended, relevance, 3) == pytest.approx(1.0)


def test_ndcg_at_k_wrong_ranking():
    recommended = [3, 2, 1]

    relevance = {
        1: 5,
        2: 4,
        3: 3,
    }

    assert ndcg_at_k(recommended, relevance, 3) < 1.0


def test_empty_relevant_items():
    assert precision_at_k([1, 2], set(), 2) == 0.0
    assert recall_at_k([1, 2], set(), 2) == 0.0


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        precision_at_k([1], {1}, k)


def test_duplicate_recommendations():
    with pytest.raises(ValueError):
        precision_at_k([1, 1, 2], {1}, 3)
