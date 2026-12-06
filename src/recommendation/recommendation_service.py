
import pandas as pd


class RecommendationService:
    """
    Unified interface for the trained recommendation models.

    Supports:
    1. Personalized recommendations for known users.
    2. Popularity fallback for unknown users.
    3. Similar movie recommendations.
    4. General popular movie recommendations.

    All returned movie IDs are original MovieLens IDs.
    """

    OUTPUT_COLUMNS = [
        "movieId",
        "title",
        "score",
        "source"
    ]

    def __init__(self, training_pipeline):

        if not getattr(training_pipeline, "is_fitted", False):
            raise RuntimeError(
                "Training pipeline must be fitted first."
            )

        self.pipeline = training_pipeline

        self.collaborative_model = (
            training_pipeline.collaborative_model
        )

        self.popularity_model = (
            training_pipeline.popularity_model
        )

        self.content_model = (
            training_pipeline.content_model
        )

        self.user_to_index = training_pipeline.user_to_index
        self.movie_to_index = training_pipeline.movie_to_index

        self.index_to_user = training_pipeline.index_to_user
        self.index_to_movie = training_pipeline.index_to_movie

        # Full movie catalogue from the content model.
        self.movies = (
            self.content_model.recommender.movies[
                ["movieId", "title"]
            ].copy()
        )

        self.movie_titles = dict(
            zip(
                self.movies["movieId"],
                self.movies["title"]
            )
        )

    @staticmethod
    def _validate_top_n(top_n):

        if isinstance(top_n, bool) or not isinstance(top_n, int):
            raise TypeError("top_n must be an integer.")

        if top_n <= 0:
            raise ValueError("top_n must be positive.")

    def _empty_result(self):

        return pd.DataFrame(
            columns=self.OUTPUT_COLUMNS
        )

    def _format_result(self, records):

        if not records:
            return self._empty_result()

        result = pd.DataFrame(records)

        return result[self.OUTPUT_COLUMNS].reset_index(
            drop=True
        )

    def _get_watched_movie_ids(self, user_idx):

        user_row = (
            self.pipeline.interaction_matrix.getrow(
                user_idx
            )
        )

        return {
            self.index_to_movie[movie_idx]
            for movie_idx in user_row.indices
        }

    def _get_popular_recommendations(
        self,
        top_n,
        exclude_movie_ids=None
    ):

        recommendations = self.popularity_model.recommend(
            top_n=top_n,
            exclude_movie_ids=exclude_movie_ids
        )

        records = []

        for row in recommendations.itertuples(index=False):

            records.append({
                "movieId": row.movieId,
                "title": row.title,
                "score": float(row.popularity_score),
                "source": "popularity"
            })

        return records

    def recommend_for_user(
        self,
        user_id,
        top_n=10
    ):
        """
        Generate personalized recommendations.

        Unknown users receive popularity-based
        recommendations.

        Known users receive collaborative recommendations.
        Popularity fills any remaining recommendation slots.
        """

        self._validate_top_n(top_n)

        # Cold-start: unknown user.
        if user_id not in self.user_to_index:

            records = self._get_popular_recommendations(
                top_n=top_n
            )

            return self._format_result(records)

        user_idx = self.user_to_index[user_id]

        watched_movie_ids = (
            self._get_watched_movie_ids(user_idx)
        )

        # Generate collaborative recommendations.
        collaborative_results = (
            self.collaborative_model.recommend(
                user_idx=user_idx,
                top_n=top_n
            )
        )

        records = []
        recommended_movie_ids = set()

        for movie_idx, predicted_rating in collaborative_results:

            movie_id = self.index_to_movie[movie_idx]

            records.append({
                "movieId": movie_id,
                "title": self.movie_titles.get(
                    movie_id, "Unknown"
                ),
                "score": float(predicted_rating),
                "source": "collaborative"
            })

            recommended_movie_ids.add(movie_id)

        # Fill remaining slots using popularity.
        remaining = top_n - len(records)

        if remaining > 0:

            excluded_ids = (
                watched_movie_ids
                | recommended_movie_ids
            )

            fallback_records = (
                self._get_popular_recommendations(
                    top_n=remaining,
                    exclude_movie_ids=excluded_ids
                )
            )

            records.extend(fallback_records)

        return self._format_result(
            records[:top_n]
        )

    def recommend_similar_movies(
        self,
        movie_id,
        top_n=10
    ):
        """
        Generate content-based recommendations
        for a given movie.
        """

        self._validate_top_n(top_n)

        recommendations = (
            self.content_model.recommend(
                movie_id=movie_id,
                top_n=top_n
            )
        )

        records = []

        for row in recommendations.itertuples(index=False):

            records.append({
                "movieId": row.movieId,
                "title": row.title,
                "score": float(row.similarity),
                "source": "content_based"
            })

        return self._format_result(records)

    def recommend_popular(self, top_n=10):
        """
        Return general popularity-based recommendations.
        """

        self._validate_top_n(top_n)

        records = self._get_popular_recommendations(
            top_n=top_n
        )

        return self._format_result(records)
