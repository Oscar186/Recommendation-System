
import math
from collections.abc import Iterable, Mapping


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")


def precision_at_k(
    recommended: Iterable[int],
    relevant: Iterable[int],
    k: int = 10,
) -> float:
    """Calculate Precision@K using binary relevance."""
    _validate_k(k)

    recommended = list(recommended)

    if len(recommended) != len(set(recommended)):
        raise ValueError("Recommended items must be unique")

    recommended = recommended[:k]
    relevant = set(relevant)

    if len(recommended) != len(set(recommended)):
        raise ValueError("Recommended items must be unique")

    hits = sum(item in relevant for item in recommended)

    return hits / k


def recall_at_k(
    recommended: Iterable[int],
    relevant: Iterable[int],
    k: int = 10,
) -> float:
    """Calculate Recall@K using binary relevance."""
    _validate_k(k)

    recommended = list(recommended)

    if len(recommended) != len(set(recommended)):
        raise ValueError("Recommended items must be unique")

    recommended = recommended[:k]
    relevant = set(relevant)

    if len(recommended) != len(set(recommended)):
        raise ValueError("Recommended items must be unique")

    if not relevant:
        return 0.0

    hits = sum(item in relevant for item in recommended)

    return hits / len(relevant)


def ndcg_at_k(
    recommended: Iterable[int],
    relevance: Mapping[int, float],
    k: int = 10,
) -> float:
    """
    Calculate NDCG@K using graded relevance.

    Gain = 2^relevance - 1
    Discount = log2(position + 1)
    """
    _validate_k(k)

    recommended = list(recommended)

    if len(recommended) != len(set(recommended)):
        raise ValueError("Recommended items must be unique")

    recommended = recommended[:k]

    if any(
        not isinstance(score, (int, float))
        or isinstance(score, bool)
        or not math.isfinite(score)
        or score < 0
        for score in relevance.values()
    ):
        raise ValueError(
            "Relevance scores must be finite and non-negative"
        )

    def dcg(items):
        return sum(
            (2 ** relevance.get(item, 0) - 1)
            / math.log2(position + 2)
            for position, item in enumerate(items)
        )

    actual_dcg = dcg(recommended)

    ideal_items = sorted(
        relevance,
        key=lambda item: relevance[item],
        reverse=True,
    )[:k]

    ideal_dcg = dcg(ideal_items)

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg
