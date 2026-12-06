
import pandas as pd

from src.recommendation.hybrid_recommender import HybridRecommender


class RecommendationService:
    """
    Unified interface for the trained recommendation models.

    Supports:
    1. Hybrid personalized recommendations for known users.
    2. Popularity fallback for unknown users.
    3. Similar movie recommendations.
    4. General popular movie recommendations.

    All returned movie IDs are original MovieLens IDs.
    """

    OUTPUT_COLUMNS = [
        "movieId",
        "title",
        "score",
        "source",
    ]

    def __init__(self, training_pipeline):

        if not getattr(training_pipeline, "is_fitted", False):
            raise RuntimeError(
                "Training pipeline must be fitted first."
            )

        self.pipeline = training_pipeline

        # Main personalized recommendation engine.
        self.hybrid_model = HybridRecommender(
            training_pipeline=training_pipeline
        )

        # Retain these models for the existing public methods.
        self.content_model = training_pipeline.content_model
        self.popularity_model = training_pipeline.popularity_model

    @staticmethod
    def _validate_top_n(top_n):

        if isinstance(top_n, bool) or not isinstance(top_n, int):
            raise TypeError("top_n must be an integer.")

        if top_n <= 0:
            raise ValueError("top_n must be positive.")

    def _empty_result(self):

        return pd.DataFrame(columns=self.OUTPUT_COLUMNS)

    def _format_result(self, recommendations):

        if recommendations is None or recommendations.empty:
            return self._empty_result()

        missing_columns = [
            column
            for column in self.OUTPUT_COLUMNS
            if column not in recommendations.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Recommendation results are missing columns: "
                f"{missing_columns}"
            )

        return (
            recommendations[self.OUTPUT_COLUMNS]
            .copy()
            .reset_index(drop=True)
        )

    def recommend_for_user(self, user_id, top_n=10):
        """
        Generate personalized recommendations through the
        hybrid recommendation engine.

        Known users receive hybrid recommendations.
        Unknown users receive the hybrid engine's popularity fallback.
        """

        self._validate_top_n(top_n)

        recommendations = self.hybrid_model.recommend_for_user(
            user_id=user_id,
            top_n=top_n,
        )

        return self._format_result(recommendations)

    def recommend_similar_movies(self, movie_id, top_n=10):
        """
        Generate content-based recommendations for a given movie.
        """

        self._validate_top_n(top_n)

        recommendations = self.content_model.recommend(
            movie_id=movie_id,
            top_n=top_n,
        )

        if recommendations.empty:
            return self._empty_result()

        records = []

        for row in recommendations.itertuples(index=False):
            records.append({
                "movieId": row.movieId,
                "title": row.title,
                "score": float(row.similarity),
                "source": "content_based",
            })

        return pd.DataFrame(
            records,
            columns=self.OUTPUT_COLUMNS,
        ).reset_index(drop=True)

    def recommend_popular(self, top_n=10):
        """
        Return general popularity-based recommendations.
        """

        self._validate_top_n(top_n)

        recommendations = self.popularity_model.recommend(
            top_n=top_n,
        )

        if recommendations.empty:
            return self._empty_result()

        records = []

        for row in recommendations.itertuples(index=False):
            records.append({
                "movieId": row.movieId,
                "title": row.title,
                "score": float(row.popularity_score),
                "source": "popularity",
            })

        return pd.DataFrame(
            records,
            columns=self.OUTPUT_COLUMNS,
        ).reset_index(drop=True)
