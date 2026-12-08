
from collections.abc import Mapping

import pandas as pd

from src.evaluation.evaluator import RecommendationEvaluator
from src.recommendation.hybrid_recommender import HybridRecommender


class BaselineEvaluator:
    """Evaluate baseline and hybrid recommenders on held-out data."""

    def __init__(self, k=10, relevance_threshold=4.0):
        self.evaluator = RecommendationEvaluator(
            k=k,
            relevance_threshold=relevance_threshold,
        )
        self.k = k

    def _validate_pipeline(self, pipeline):
        if not getattr(pipeline, "is_fitted", False):
            raise RuntimeError("Training pipeline must be fitted first.")

        required = [
            "train_ratings",
            "validation_ratings",
            "interaction_matrix",
            "collaborative_model",
            "popularity_model",
            "content_model",
            "user_to_index",
            "index_to_movie",
        ]

        for attribute in required:
            if not hasattr(pipeline, attribute):
                raise AttributeError(
                    f"Pipeline missing attribute: {attribute}"
                )

    @staticmethod
    def _get_watched_movies(train_ratings, user_id):
        return set(
            train_ratings.loc[
                train_ratings["userId"] == user_id, "movieId"
            ].tolist()
        )

    def _evaluate_content(self, pipeline, users):
        recommendations = {}

        for index, user_id in enumerate(users, start=1):
            if index % 50 == 0 or index == 1:
                print(f"Content: {index}/{len(users)}", flush=True)

            watched = self._get_watched_movies(
                pipeline.train_ratings, user_id
            )

            results = pipeline.content_model.recommend_for_user(
                ratings=pipeline.train_ratings,
                user_id=user_id,
                top_n=self.k,
                neutral_rating=3.0,
                exclude_movie_ids=watched,
            )
            recommendations[user_id] = results["movieId"].tolist()

        return recommendations

    def _evaluate_collaborative(self, pipeline, users):
        recommendations = {}

        for index, user_id in enumerate(users, start=1):
            if index % 50 == 0 or index == 1:
                print(
                    f"Collaborative: {index}/{len(users)}",
                    flush=True,
                )

            user_idx = pipeline.user_to_index[user_id]
            results = pipeline.collaborative_model.recommend(
                user_idx=user_idx,
                top_n=self.k,
            )

            recommendations[user_id] = [
                pipeline.index_to_movie[movie_idx]
                for movie_idx, _ in results
            ]

        return recommendations

    def _evaluate_popularity(self, pipeline, users):
        recommendations = {}

        for user_id in users:
            watched = self._get_watched_movies(
                pipeline.train_ratings, user_id
            )
            results = pipeline.popularity_model.recommend(
                top_n=self.k,
                exclude_movie_ids=watched,
            )
            recommendations[user_id] = results["movieId"].tolist()

        return recommendations

    def _evaluate_hybrid(self, pipeline, users, weights=None):
        hybrid_model = HybridRecommender(
            training_pipeline=pipeline,
            limited_history_weights=weights,
            strong_history_weights=weights,
        )

        recommendations = {}

        for index, user_id in enumerate(users, start=1):
            if index % 50 == 0 or index == 1:
                print(f"Hybrid: {index}/{len(users)}", flush=True)

            results = hybrid_model.recommend_for_user(
                user_id=user_id,
                top_n=self.k,
            )
            recommendations[user_id] = (
                results["movieId"].tolist()
                if not results.empty else []
            )

        return recommendations

    def _recommendation_diagnostics(
        self, recommendations, interactions, pipeline
    ):
        relevant_by_user = (
            interactions.loc[
                interactions["rating"]
                >= self.evaluator.relevance_threshold
            ]
            .groupby("userId")["movieId"]
            .apply(set)
            .to_dict()
        )

        all_recommended = set()
        total_recommendations = 0
        users_with_recommendations = 0
        hit_count = 0

        for user_id, movie_ids in recommendations.items():
            movie_ids = list(movie_ids)
            total_recommendations += len(movie_ids)

            if movie_ids:
                users_with_recommendations += 1

            all_recommended.update(movie_ids)
            hit_count += len(
                set(movie_ids) & relevant_by_user.get(user_id, set())
            )

        catalog_size = pipeline.interaction_matrix.shape[1]

        return {
            "users_with_recommendations": users_with_recommendations,
            "total_recommendations": total_recommendations,
            "average_recommendations_per_user": (
                total_recommendations / len(recommendations)
                if recommendations else 0.0
            ),
            "relevant_hits": hit_count,
            "unique_movies_recommended": len(all_recommended),
            "catalog_coverage": (
                len(all_recommended) / catalog_size
                if catalog_size else 0.0
            ),
        }

    def evaluate_hybrid(
        self, pipeline, interactions, weights=None
    ):
        """Evaluate only the hybrid model on the supplied split."""
        self._validate_pipeline(pipeline)

        if interactions is None or interactions.empty:
            raise ValueError("Evaluation interactions cannot be empty.")

        users = interactions["userId"].unique().tolist()

        recommendations = self._evaluate_hybrid(
            pipeline, users, weights=weights
        )

        metrics = self.evaluator.evaluate(
            recommendations=recommendations,
            test_interactions=interactions,
        )

        diagnostics = self._recommendation_diagnostics(
            recommendations,
            interactions,
            pipeline,
        )

        return {**metrics, **diagnostics}

    def evaluate(self, pipeline):
        """Evaluate content, collaborative, popularity and hybrid models."""
        self._validate_pipeline(pipeline)

        validation = pipeline.validation_ratings
        if validation is None or validation.empty:
            raise ValueError("Validation ratings cannot be empty.")

        users = validation["userId"].unique().tolist()

        print("\n========== BASELINE EVALUATION ==========")

        model_recommendations = {
            "content_based": self._evaluate_content(pipeline, users),
            "collaborative": self._evaluate_collaborative(pipeline, users),
            "popularity": self._evaluate_popularity(pipeline, users),
            "hybrid": self._evaluate_hybrid(pipeline, users),
        }

        results = {}

        for model_name, recommendations in model_recommendations.items():
            print(f"\nEvaluating {model_name}...")

            ranking_metrics = self.evaluator.evaluate(
                recommendations=recommendations,
                test_interactions=validation,
            )

            diagnostics = self._recommendation_diagnostics(
                recommendations, validation, pipeline
            )

            results[model_name] = {
                **ranking_metrics,
                **diagnostics,
            }

            print(f"\n----- {model_name.upper()} -----")
            for name, value in results[model_name].items():
                if isinstance(value, float):
                    print(f"{name}: {value:.6f}")
                else:
                    print(f"{name}: {value}")

        print("\nBaseline evaluation completed.")
        return results
