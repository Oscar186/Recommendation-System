
from collections.abc import Iterable, Mapping

import pandas as pd
import numpy as np
from src.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
)


class RecommendationEvaluator:
    """Evaluate recommendation results against held-out interactions."""

    REQUIRED_COLUMNS = {"userId", "movieId", "rating"}

    def __init__(
        self,
        k: int = 10,
        relevance_threshold: float = 4.0,
    ):
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer")

        if (isinstance(relevance_threshold, bool) or not isinstance(relevance_threshold,(int, float, np.number),) or not np.isfinite(relevance_threshold) or relevance_threshold < 0):
            raise ValueError(
                "relevance_threshold must be finite "
                "and non-negative"
            )

        self.k = k
        self.relevance_threshold = float(relevance_threshold)

    def evaluate(
        self,
        recommendations: Mapping[int, Iterable[int]],
        test_interactions: pd.DataFrame,
    ) -> dict:
        """
        Evaluate recommendations for users present in test data.

        recommendations:
            {user_id: [movie_id_1, movie_id_2, ...]}

        test_interactions:
            DataFrame containing userId, movieId, rating.
        """

        if not isinstance(test_interactions, pd.DataFrame):
            raise TypeError("test_interactions must be a DataFrame")

        missing = self.REQUIRED_COLUMNS - set(test_interactions.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        if test_interactions.empty:
            raise ValueError("test_interactions cannot be empty")

        if test_interactions[list(self.REQUIRED_COLUMNS)].isnull().any().any():
            raise ValueError("Test interactions contain null values")

        if test_interactions.duplicated(
            subset=["userId", "movieId"]
        ).any():
            raise ValueError("Duplicate user-movie interactions found")

        if not isinstance(recommendations, Mapping):
            raise TypeError("recommendations must be a mapping")

        results = []

    
        results = []

        grouped_data = test_interactions.groupby("userId")

        for user_id, user_data in grouped_data:
            recommended = recommendations.get(user_id, [])

            if recommended is None:
                raise ValueError(
                    f"Recommendations cannot be None for user {user_id}"
                )

            if isinstance(recommended, (str, bytes)):
                raise TypeError(
                    f"Recommendations must be an iterable of movie IDs "
                    f"for user {user_id}"
                )

            try:
                recommended = list(recommended)
            except TypeError as exc:
                raise TypeError(
                    f"Invalid recommendations for user {user_id}"
                ) from exc

            if len(recommended) != len(set(recommended)):
                raise ValueError(
                    f"Duplicate movie recommendations found for user {user_id}"
                )

            # Keep only relevant items for precision and recall.
            relevant_data = user_data[
                user_data["rating"] >= self.relevance_threshold
            ]

            relevant_items = set(relevant_data["movieId"])

            # Preserve rating strength for graded NDCG.
            relevance_scores = {
                row.movieId: (
                    float(row.rating)
                    if row.rating >= self.relevance_threshold
                    else 0.0
                )
                for row in user_data.itertuples(index=False)
            }

            precision = precision_at_k(
                recommended, relevant_items, self.k
            )

            results.append({
                "userId": user_id,
                "precision": precision,
                "recall": (
                    recall_at_k(
                        recommended, relevant_items, self.k
                    )
                    if relevant_items else None
                ),
                "ndcg": (
                    ndcg_at_k(
                        recommended, relevance_scores, self.k
                    )
                    if relevant_items else None
                ),
                "relevant_items": len(relevant_items),
            })


        results_df = pd.DataFrame(results)

        return {
            f"precision@{self.k}": float(
                results_df["precision"].mean()
            ),
            f"recall@{self.k}": float(
                results_df["recall"].mean()
            ) if results_df["recall"].notna().any() else 0.0,
            f"ndcg@{self.k}": float(
                results_df["ndcg"].mean()
            ) if results_df["ndcg"].notna().any() else 0.0,
            "users_evaluated": int(len(results_df)),
            "users_with_relevant_items": int(
                results_df["recall"].notna().sum()
            ),
        }
