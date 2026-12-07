
import numpy as np
import pandas as pd


class HybridRecommender:
    """
    Weighted hybrid recommendation engine.

    Combines:
        1. Personalized Content-Based Filtering
        2. User-Based Collaborative Filtering
        3. Popularity-Based Filtering

    Selects hybrid weights according to the user's available
    training rating history.
    """

    COMPONENTS = (
        "content",
        "collaborative",
        "popularity",
    )

    OUTPUT_COLUMNS = [
        "movieId",
        "title",
        "score",
        "source",
        "content_score",
        "collaborative_score",
        "popularity_score",
    ]

    DEFAULT_WEIGHTS = {
        "content": 0.30,
        "collaborative": 0.50,
        "popularity": 0.20,
    }

    LIMITED_HISTORY_WEIGHTS = {
        "content": 0.35,
        "collaborative": 0.25,
        "popularity": 0.40,
    }

    STRONG_HISTORY_WEIGHTS = {
        "content": 0.40,
        "collaborative": 0.45,
        "popularity": 0.15,
    }

    def __init__(
        self,
        training_pipeline,
        weights=None,
        candidate_multiplier=5,
        neutral_rating=3.0,
        min_history_for_strong_personalization=10,
        limited_history_weights=None,
        strong_history_weights=None,
    ):
        if not getattr(training_pipeline, "is_fitted", False):
            raise RuntimeError(
                "Training pipeline must be fitted first."
            )

        # Validate configuration before accessing model artifacts.
        self.weights = self._validate_weights(
            weights if weights is not None
            else self.DEFAULT_WEIGHTS
        )

        self.limited_history_weights = self._validate_weights(
            limited_history_weights
            if limited_history_weights is not None
            else self.LIMITED_HISTORY_WEIGHTS
        )

        self.strong_history_weights = self._validate_weights(
            strong_history_weights
            if strong_history_weights is not None
            else self.STRONG_HISTORY_WEIGHTS
        )

        self.candidate_multiplier = self._validate_positive_int(
            candidate_multiplier,
            "candidate_multiplier",
        )

        self.min_history_for_strong_personalization = (
            self._validate_positive_int(
                min_history_for_strong_personalization,
                "min_history_for_strong_personalization",
            )
        )

        if (
            isinstance(neutral_rating, bool)
            or not isinstance(
                neutral_rating,
                (int, float, np.number),
            )
        ):
            raise TypeError("neutral_rating must be numeric.")

        if not np.isfinite(neutral_rating):
            raise ValueError("neutral_rating must be finite.")

        self.neutral_rating = float(neutral_rating)

        # Access trained models.
        self.pipeline = training_pipeline

        self.content_model = training_pipeline.content_model
        self.collaborative_model = (
            training_pipeline.collaborative_model
        )
        self.popularity_model = training_pipeline.popularity_model

        self.train_ratings = training_pipeline.train_ratings
        self.interaction_matrix = (
            training_pipeline.interaction_matrix
        )

        self.user_to_index = training_pipeline.user_to_index
        self.index_to_movie = training_pipeline.index_to_movie

        self.movies = (
            self.content_model.recommender.movies[
                ["movieId", "title"]
            ].copy()
        )

        self.movie_titles = dict(
            zip(self.movies["movieId"], self.movies["title"])
        )

    @classmethod
    def _validate_weights(cls, weights):

        if not isinstance(weights, dict):
            raise TypeError("weights must be a dictionary.")

        if set(weights) != set(cls.COMPONENTS):
            raise ValueError(
                f"Weights must contain exactly: {cls.COMPONENTS}"
            )

        validated = {}

        for component, weight in weights.items():

            if (
                isinstance(weight, bool)
                or not isinstance(
                    weight,
                    (int, float, np.number),
                )
            ):
                raise TypeError(
                    f"Weight for {component} must be numeric."
                )

            if not np.isfinite(weight) or weight < 0:
                raise ValueError(
                    f"Weight for {component} must be finite "
                    "and non-negative."
                )

            validated[component] = float(weight)

        if not np.isclose(sum(validated.values()), 1.0):
            raise ValueError("Hybrid weights must sum to 1.0.")

        return validated

    @staticmethod
    def _validate_positive_int(value, name):

        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer.")

        if value <= 0:
            raise ValueError(f"{name} must be positive.")

        return value

    @staticmethod
    def _empty_result():

        return pd.DataFrame(
            columns=HybridRecommender.OUTPUT_COLUMNS
        )

    def _get_user_history_count(self, user_id):
        """
        Count the user's available training interactions.
        """

        return int(
            self.train_ratings["userId"].eq(user_id).sum()
        )

    def _get_watched_movie_ids(self, user_idx):

        user_row = self.interaction_matrix.getrow(user_idx)

        return {
            self.index_to_movie[movie_idx]
            for movie_idx in user_row.indices
        }

    @staticmethod
    def _normalize_scores(raw_scores):
        """
        Apply min-max normalization independently
        to each recommendation component.
        """

        if not raw_scores:
            return {}

        values = np.asarray(
            list(raw_scores.values()),
            dtype=float,
        )

        minimum = values.min()
        maximum = values.max()

        if np.isclose(maximum, minimum):
            return {
                movie_id: 1.0
                for movie_id in raw_scores
            }

        return {
            movie_id: float(
                (score - minimum) / (maximum - minimum)
            )
            for movie_id, score in raw_scores.items()
        }

    def _get_weights_for_history(self, history_count):
        """
        Select hybrid weights based on available user history.
        """

        if history_count < self.min_history_for_strong_personalization:
            return self.limited_history_weights

        return self.strong_history_weights

    def _collect_content_candidates(
        self,
        user_id,
        candidate_count,
        watched_movie_ids,
    ):

        results = self.content_model.recommend_for_user(
            ratings=self.train_ratings,
            user_id=user_id,
            top_n=candidate_count,
            neutral_rating=self.neutral_rating,
            exclude_movie_ids=watched_movie_ids,
        )

        return {
            row.movieId: float(row.similarity)
            for row in results.itertuples(index=False)
        }

    def _collect_collaborative_candidates(
        self,
        user_idx,
        candidate_count,
    ):

        results = self.collaborative_model.recommend(
            user_idx=user_idx,
            top_n=candidate_count,
        )

        candidates = {}

        for movie_idx, predicted_rating in results:

            movie_id = self.index_to_movie[movie_idx]

            candidates[movie_id] = float(predicted_rating)

        return candidates

    def _collect_popularity_candidates(
        self,
        candidate_count,
        watched_movie_ids,
    ):

        results = self.popularity_model.recommend(
            top_n=candidate_count,
            exclude_movie_ids=watched_movie_ids,
        )

        return {
            row.movieId: float(row.popularity_score)
            for row in results.itertuples(index=False)
        }

    def _rank_candidates(
        self,
        component_scores,
        top_n,
        weights=None,
    ):
        """
        Normalize component scores and calculate weighted
        hybrid scores.
        """

        active_weights = (
            self.weights if weights is None else weights
        )

        normalized_scores = {
            component: self._normalize_scores(
                component_scores[component]
            )
            for component in self.COMPONENTS
        }

        candidate_ids = set()

        for scores in normalized_scores.values():
            candidate_ids.update(scores.keys())

        if not candidate_ids:
            return self._empty_result()

        records = []

        for movie_id in candidate_ids:

            content_score = normalized_scores[
                "content"
            ].get(movie_id, 0.0)

            collaborative_score = normalized_scores[
                "collaborative"
            ].get(movie_id, 0.0)

            popularity_score = normalized_scores[
                "popularity"
            ].get(movie_id, 0.0)

            hybrid_score = (
                active_weights["content"] * content_score
                + active_weights["collaborative"]
                * collaborative_score
                + active_weights["popularity"] * popularity_score
            )

            evidence_count = sum([
                movie_id in normalized_scores["content"],
                movie_id in normalized_scores["collaborative"],
                movie_id in normalized_scores["popularity"],
            ])

            records.append({
                "movieId": movie_id,
                "title": self.movie_titles.get(
                    movie_id,
                    "Unknown",
                ),
                "score": float(hybrid_score),
                "source": "hybrid",
                "content_score": content_score,
                "collaborative_score": collaborative_score,
                "popularity_score": popularity_score,
                "evidence_count": evidence_count,
            })

        result = pd.DataFrame(records)

        result = result.sort_values(
            by=["score", "evidence_count", "movieId"],
            ascending=[False, False, True],
            kind="stable",
        )

        return (
            result.head(top_n)[self.OUTPUT_COLUMNS]
            .reset_index(drop=True)
        )

    def recommend_for_user(
        self,
        user_id,
        top_n=10,
    ):
        """
        Generate recommendations based on user rating history.

        Strategy:
            No history:
                Popularity fallback.

            Limited history:
                Hybrid with limited-history weights.

            Sufficient history:
                Hybrid with stronger-personalization weights.
        """

        self._validate_positive_int(top_n, "top_n")

        history_count = self._get_user_history_count(user_id)

        # Cold-start: unknown user or no available training history.
        if (
            user_id not in self.user_to_index
            or history_count == 0
        ):

            results = self.popularity_model.recommend(
                top_n=top_n,
            )

            if results.empty:
                return self._empty_result()

            raw_scores = {
                row.movieId: float(row.popularity_score)
                for row in results.itertuples(index=False)
            }

            normalized = self._normalize_scores(raw_scores)

            records = []

            for row in results.itertuples(index=False):

                records.append({
                    "movieId": row.movieId,
                    "title": row.title,
                    "score": normalized[row.movieId],
                    "source": "popularity_fallback",
                    "content_score": 0.0,
                    "collaborative_score": 0.0,
                    "popularity_score": normalized[row.movieId],
                })

            return pd.DataFrame(
                records,
                columns=self.OUTPUT_COLUMNS,
            ).head(top_n).reset_index(drop=True)

        user_idx = self.user_to_index[user_id]

        watched_movie_ids = self._get_watched_movie_ids(
            user_idx
        )

        # Select weights according to the user's history.
        selected_weights = self._get_weights_for_history(
            history_count
        )

        candidate_count = (
            top_n * self.candidate_multiplier
        )

        component_scores = {
            "content": {},
            "collaborative": {},
            "popularity": {},
        }

        component_scores["content"] = (
            self._collect_content_candidates(
                user_id,
                candidate_count,
                watched_movie_ids,
            )
        )

        component_scores["collaborative"] = (
            self._collect_collaborative_candidates(
                user_idx,
                candidate_count,
            )
        )

        component_scores["popularity"] = (
            self._collect_popularity_candidates(
                candidate_count,
                watched_movie_ids,
            )
        )

        # Remove watched movies defensively from every source.
        for component in self.COMPONENTS:

            component_scores[component] = {
                movie_id: score
                for movie_id, score
                in component_scores[component].items()
                if movie_id not in watched_movie_ids
            }

        return self._rank_candidates(
            component_scores=component_scores,
            top_n=top_n,
            weights=selected_weights,
        )
