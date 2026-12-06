
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

from src.recommendation.content_based.feature_builder import (
    MovieFeatureBuilder
)
from src.recommendation.content_based.tfidf_vectorizer import (
    MovieTfidfVectorizer
)
from src.recommendation.content_based.recommendation import (
    MovieRecommender
)


class ContentBasedRecommenderPipeline:
    """
    End-to-end content-based recommendation pipeline.

    Supports:
    1. Movie-to-movie recommendations.
    2. Personalized recommendations using user rating history.
    """

    USER_RATING_COLUMNS = {
        "userId",
        "movieId",
        "rating"
    }

    def __init__(self, max_features=None):

        self.feature_builder = MovieFeatureBuilder()

        self.vectorizer = MovieTfidfVectorizer(
            max_features=max_features
        )

        self.recommender = None
        self.features_df = None
        self.tfidf_matrix = None

    def fit(self, datasets):
        """Build movie features and fit the TF-IDF recommender."""

        self.features_df = self.feature_builder.build_features(
            datasets
        )

        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.features_df
        )

        self.recommender = MovieRecommender(
            self.features_df,
            self.tfidf_matrix
        )

        return self

    def _check_fitted(self):

        if self.recommender is None:
            raise RuntimeError(
                "Pipeline has not been fitted. Call fit() first."
            )

    @staticmethod
    def _empty_recommendations():

        return pd.DataFrame(
            columns=["movieId", "title", "similarity"]
        )

    def recommend(self, movie_id, top_n=10):
        """Generate movie-to-movie recommendations."""

        self._check_fitted()

        return self.recommender.recommend(
            movie_id=movie_id,
            top_n=top_n
        )

    def recommend_for_user(
        self,
        ratings: pd.DataFrame,
        user_id,
        top_n: int = 10,
        neutral_rating: float = 3.0,
        exclude_movie_ids=None
    ):
        """
        Generate personalized content-based recommendations.

        Builds a weighted user preference vector from the
        user's rating history and compares it against all
        movie TF-IDF vectors.

        Movies already rated by the user are excluded.

        Returns
        -------
        pd.DataFrame
            movieId, title, similarity
        """

        self._check_fitted()

        # Validate top_n.
        if isinstance(top_n, bool) or not isinstance(top_n, int):
            raise TypeError("top_n must be an integer.")

        if top_n <= 0:
            raise ValueError("top_n must be positive.")

        # Validate neutral rating.
        if (
            isinstance(neutral_rating, bool)
            or not isinstance(neutral_rating, (int, float, np.number))
        ):
            raise TypeError("neutral_rating must be numeric.")

        if not np.isfinite(neutral_rating):
            raise ValueError("neutral_rating must be finite.")

        # Validate ratings DataFrame.
        if not isinstance(ratings, pd.DataFrame):
            raise TypeError("ratings must be a pandas DataFrame.")

        missing_columns = (
            self.USER_RATING_COLUMNS - set(ratings.columns)
        )

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {sorted(missing_columns)}"
            )

        user_ratings = ratings.loc[
            ratings["userId"] == user_id,
            ["userId", "movieId", "rating"]
        ].copy()

        if user_ratings.empty:
            return self._empty_recommendations()

        if user_ratings[["movieId", "rating"]].isnull().any().any():
            raise ValueError(
                "User movie IDs and ratings cannot contain null values."
            )

        if user_ratings["movieId"].duplicated().any():
            raise ValueError(
                "Duplicate user-movie interactions found."
            )

        try:
            user_ratings["rating"] = pd.to_numeric(
                user_ratings["rating"],
                errors="raise"
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "User ratings must be numeric."
            ) from exc

        if not np.isfinite(
            user_ratings["rating"].to_numpy(dtype=float)
        ).all():
            raise ValueError("User ratings must be finite.")

        # Map original movie IDs to TF-IDF row positions.
        movie_catalog = self.recommender.movies

        movie_to_index = {
            movie_id: index
            for index, movie_id in enumerate(
                movie_catalog["movieId"].tolist()
            )
        }

        # Keep only movies available in the content catalog.
        known_ratings = user_ratings[
            user_ratings["movieId"].isin(movie_to_index)
        ].copy()

        if known_ratings.empty:
            return self._empty_recommendations()

        rated_indices = known_ratings["movieId"].map(
            movie_to_index
        ).to_numpy(dtype=int)

        # Calculate preference weights.
        rating_weights = (
            known_ratings["rating"].to_numpy(dtype=float)
            - float(neutral_rating)
        )

        # Retrieve TF-IDF vectors for previously rated movies.
        rated_movie_vectors = self.tfidf_matrix[rated_indices]

        # Weighted sum of movie vectors creates the user profile.
        user_profile = (
            csr_matrix(rating_weights.reshape(1, -1))
            @ rated_movie_vectors
        )

        user_profile = csr_matrix(user_profile)

        # A zero profile has no usable content preference signal.
        if (
            user_profile.nnz == 0
            or np.linalg.norm(user_profile.data) == 0
        ):
            return self._empty_recommendations()

        # Compare the user profile against the complete catalog.
        similarities = cosine_similarity(
            user_profile,
            self.tfidf_matrix
        ).ravel()

        # Always exclude movies already rated by the user.
        excluded_ids = set(
            user_ratings["movieId"].tolist()
        )

        if exclude_movie_ids is not None:
            excluded_ids.update(exclude_movie_ids)

        candidate_mask = (
            ~movie_catalog["movieId"].isin(excluded_ids)
        ).to_numpy()

        candidate_indices = np.flatnonzero(
            candidate_mask & np.isfinite(similarities)
        )

        if len(candidate_indices) == 0:
            return self._empty_recommendations()

        # Rank candidates by personalized cosine similarity.
        ranked_indices = candidate_indices[
            np.argsort(
                -similarities[candidate_indices],
                kind="stable"
            )
        ]

        ranked_indices = ranked_indices[:top_n]

        recommendations = movie_catalog.iloc[
            ranked_indices
        ][["movieId", "title"]].copy()

        recommendations["similarity"] = (
            similarities[ranked_indices]
        )

        return recommendations.reset_index(drop=True)
