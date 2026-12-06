
import pandas as pd


class PopularityRecommender:

    def __init__(self, min_ratings: int = 20):

        if not isinstance(min_ratings, int) or isinstance(min_ratings, bool):
            raise TypeError("min_ratings must be an integer.")

        if min_ratings <= 0:
            raise ValueError("min_ratings must be positive.")

        self.min_ratings = min_ratings
        self.popularity_scores = None
        self.global_mean = None
        self.is_fitted = False

    def fit(
        self,
        ratings: pd.DataFrame,
        movies: pd.DataFrame
    ):
        """
        Calculate Bayesian weighted movie ratings.

        Fit using training ratings only.
        """

        required_rating_columns = {
            "movieId",
            "rating"
        }

        required_movie_columns = {
            "movieId",
            "title"
        }

        if not required_rating_columns.issubset(ratings.columns):
            raise ValueError("Ratings dataset is missing required columns.")

        if not required_movie_columns.issubset(movies.columns):
            raise ValueError("Movies dataset is missing required columns.")

        if ratings.empty:
            raise ValueError("Ratings dataset cannot be empty.")

        if movies.empty:
            raise ValueError("Movies dataset cannot be empty.")

        if ratings[["movieId", "rating"]].isnull().any().any():
            raise ValueError("Ratings contain null values.")

        if movies[["movieId", "title"]].isnull().any().any():
            raise ValueError("Movies contain null values.")

        if movies["movieId"].duplicated().any():
            raise ValueError("Duplicate movie IDs found.")

        if not pd.api.types.is_numeric_dtype(ratings["rating"]):
            raise TypeError("Ratings must be numeric.")

        if not pd.api.types.is_numeric_dtype(ratings["movieId"]):
            raise TypeError("Movie IDs must be numeric.")

        if not pd.api.types.is_numeric_dtype(movies["movieId"]):
            raise TypeError("Movie IDs must be numeric.")

        if not pd.api.types.is_numeric_dtype(ratings["rating"]):
            raise TypeError("Ratings must be numeric.")

        if not pd.Series(ratings["rating"]).map(
            lambda x: pd.notna(x) and float("-inf") < x < float("inf")
        ).all():
            raise ValueError("Ratings must be finite.")

        if (ratings["rating"] <= 0).any():
            raise ValueError("Ratings must be positive.")

        self.global_mean = float(
            ratings["rating"].mean()
        )

        # Calculate rating count and average rating per movie.
        movie_stats = (
            ratings.groupby("movieId")["rating"]
            .agg(
                rating_count="count",
                average_rating="mean"
            )
            .reset_index()
        )

        # Merge with the full movie catalogue.
        movie_stats = movies[
            ["movieId", "title"]
        ].merge(
            movie_stats,
            on="movieId",
            how="left"
        )

        movie_stats["rating_count"] = (
            movie_stats["rating_count"]
            .fillna(0)
            .astype(int)
        )

        # Unrated movies cannot receive a meaningful
        # rating-based popularity score.
        rated_movies = movie_stats[
            movie_stats["rating_count"] > 0
        ].copy()

        m = self.min_ratings
        C = self.global_mean

        rated_movies["popularity_score"] = (
            (
                rated_movies["rating_count"]
                / (rated_movies["rating_count"] + m)
            )
            * rated_movies["average_rating"]
            +
            (
                m
                / (rated_movies["rating_count"] + m)
            )
            * C
        )

        self.popularity_scores = rated_movies.sort_values(
            by=["popularity_score", "rating_count", "movieId"],
            ascending=[False, False, True]
        ).reset_index(drop=True)

        self.is_fitted = True

        return self

    def recommend(
        self,
        top_n: int = 10,
        exclude_movie_ids=None
    ):
        """Return the most popular movies."""

        if not self.is_fitted:
            raise RuntimeError("Model must be fitted first.")

        if not isinstance(top_n, int) or isinstance(top_n, bool):
            raise TypeError("top_n must be an integer.")

        if top_n <= 0:
            raise ValueError("top_n must be positive.")

        exclude_movie_ids = (
            set() if exclude_movie_ids is None
            else set(exclude_movie_ids)
        )

        recommendations = self.popularity_scores[
            ~self.popularity_scores["movieId"].isin(
                exclude_movie_ids
            )
        ]

        return recommendations.head(top_n).copy()
