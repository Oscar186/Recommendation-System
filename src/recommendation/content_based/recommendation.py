
import numpy as np
import pandas as pd

from scipy.sparse import issparse
from sklearn.metrics.pairwise import cosine_similarity


class MovieRecommender:
    """
    Content-based movie recommender using TF-IDF and cosine similarity.
    """

    REQUIRED_COLUMNS = {"movieId", "title", "features"}

    def __init__(self, features_df: pd.DataFrame, tfidf_matrix):
        self._validate_inputs(features_df, tfidf_matrix)

        self.movies = features_df.reset_index(drop=True).copy()
        self.tfidf_matrix = tfidf_matrix.tocsr()

    def _validate_inputs(self, features_df, tfidf_matrix):
        if not isinstance(features_df, pd.DataFrame):
            raise TypeError("features_df must be a pandas DataFrame.")

        missing_columns = self.REQUIRED_COLUMNS - set(features_df.columns)

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {sorted(missing_columns)}"
            )

        if features_df.empty:
            raise ValueError("Movie feature data cannot be empty.")

        if features_df["movieId"].isna().any():
            raise ValueError("movieId cannot contain null values.")

        if features_df["movieId"].duplicated().any():
            raise ValueError("movieId values must be unique.")

        if not issparse(tfidf_matrix):
            raise TypeError("tfidf_matrix must be a sparse matrix.")

        if tfidf_matrix.shape[0] != len(features_df):
            raise ValueError(
                "Number of TF-IDF rows must match number of movies."
            )

        if tfidf_matrix.shape[1] == 0:
            raise ValueError("TF-IDF matrix must contain features.")

    def recommend(self, movie_id: int, top_n: int = 10) -> pd.DataFrame:
        """
        Return the top-N movies similar to the selected movie.
        """

        if isinstance(top_n, bool) or not isinstance(top_n, int):
            raise TypeError("top_n must be an integer.")

        if top_n <= 0:
            raise ValueError("top_n must be greater than zero.")

        matching_indices = np.flatnonzero(
            self.movies["movieId"].to_numpy() == movie_id
        )

        if len(matching_indices) == 0:
            raise ValueError(f"Movie ID {movie_id} was not found.")

        movie_index = matching_indices[0]

        # Compare the selected movie against all movies.
        similarities = cosine_similarity(
            self.tfidf_matrix[movie_index],
            self.tfidf_matrix
        ).flatten()

        # Exclude the selected movie itself.
        similarities[movie_index] = -np.inf

        # Sort by similarity, highest first.
        ranked_indices = np.argsort(
            -similarities, kind="stable"
        )

        # Select only valid recommendations.
        ranked_indices = ranked_indices[
            np.isfinite(similarities[ranked_indices])
        ][:top_n]

        recommendations = self.movies.iloc[
            ranked_indices
        ][["movieId", "title"]].copy()

        recommendations["similarity"] = similarities[ranked_indices]

        return recommendations.reset_index(drop=True)
