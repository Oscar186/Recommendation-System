
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


class UserBasedCollaborativeFiltering:

    def __init__(self, k_neighbors: int = 20):

        if not isinstance(k_neighbors, int) or isinstance(k_neighbors, bool):
            raise TypeError("k_neighbors must be an integer.")

        if k_neighbors <= 0:
            raise ValueError("k_neighbors must be positive.")

        self.k_neighbors = k_neighbors

        self.user_item_matrix = None
        self.user_similarity = None
        self.user_means = None

        self.min_rating = None
        self.max_rating = None

    def fit(self, user_item_matrix: csr_matrix):
        """
        Fit user-based collaborative filtering
        using a sparse user-item rating matrix.
        """

        if not isinstance(user_item_matrix, csr_matrix):
            user_item_matrix = csr_matrix(user_item_matrix)

        if user_item_matrix.shape[0] == 0:
            raise ValueError("User-item matrix cannot be empty.")

        if user_item_matrix.shape[1] == 0:
            raise ValueError("Movie catalogue cannot be empty.")

        if user_item_matrix.nnz == 0:
            raise ValueError("User-item matrix has no ratings.")

        self.user_item_matrix = user_item_matrix.astype(
            np.float64
        ).copy()

        self.user_item_matrix.sort_indices()

        if not np.isfinite(self.user_item_matrix.data).all():
            raise ValueError("Ratings must be finite.")

        self.min_rating = float(
            self.user_item_matrix.data.min()
        )

        self.max_rating = float(
            self.user_item_matrix.data.max()
        )

        # Calculate each user's average rating.
        rating_counts = np.diff(
            self.user_item_matrix.indptr
        )

        rating_sums = np.asarray(
            self.user_item_matrix.sum(axis=1)
        ).ravel()

        self.user_means = np.divide(
            rating_sums,
            rating_counts,
            out=np.zeros_like(rating_sums),
            where=rating_counts != 0
        )

        # Mean-center observed ratings only.
        centered = self.user_item_matrix.copy()

        for user_idx in range(centered.shape[0]):

            start = centered.indptr[user_idx]
            end = centered.indptr[user_idx + 1]

            centered.data[start:end] -= (
                self.user_means[user_idx]
            )

        # Calculate user-user cosine similarity.
        self.user_similarity = cosine_similarity(
            centered,
            dense_output=True
        )

        # Exclude self-similarity.
        np.fill_diagonal(
            self.user_similarity,
            0.0
        )

        return self

    def _check_fitted(self):

        if self.user_similarity is None:
            raise RuntimeError("Model must be fitted first.")

    def get_similar_users(self, user_idx: int):
        """Return top-K positively similar users."""

        self._check_fitted()

        if not isinstance(user_idx, (int, np.integer)):
            raise TypeError("user_idx must be an integer.")

        if not 0 <= user_idx < self.user_similarity.shape[0]:
            raise IndexError("Invalid user index.")

        similarities = self.user_similarity[user_idx]

        valid_users = np.flatnonzero(
            similarities > 0
        )

        if len(valid_users) == 0:
            return []

        top_users = valid_users[
            np.argsort(
                similarities[valid_users]
            )[::-1]
        ][:self.k_neighbors]

        return [
            (int(idx), float(similarities[idx]))
            for idx in top_users
        ]

    def predict_rating(
        self,
        user_idx: int,
        movie_idx: int
    ):
        """
        Predict an unseen movie rating using the
        top-K similar users who actually rated the movie.
        """

        self._check_fitted()

        n_users, n_movies = self.user_item_matrix.shape

        if not isinstance(user_idx, (int, np.integer)):
            raise TypeError("user_idx must be an integer.")

        if not isinstance(movie_idx, (int, np.integer)):
            raise TypeError("movie_idx must be an integer.")

        if not 0 <= user_idx < n_users:
            raise IndexError("Invalid user index.")

        if not 0 <= movie_idx < n_movies:
            raise IndexError("Invalid movie index.")

        user_row = self.user_item_matrix.getrow(user_idx)

        # Do not predict already-rated movies.
        if user_row[0, movie_idx] != 0:
            return None

        similarities = self.user_similarity[user_idx]

        # Find all positively similar users.
        candidate_users = np.flatnonzero(
            similarities > 0
        )

        eligible_neighbors = []

        for neighbor_idx in candidate_users:

            neighbor_row = self.user_item_matrix.getrow(
                neighbor_idx
            )

            position = np.searchsorted(
                neighbor_row.indices,
                movie_idx
            )

            # Keep only users who rated this movie.
            if (
                position < len(neighbor_row.indices)
                and neighbor_row.indices[position] == movie_idx
            ):

                rating = float(
                    neighbor_row.data[position]
                )

                similarity = float(
                    similarities[neighbor_idx]
                )

                eligible_neighbors.append(
                    (neighbor_idx, similarity, rating)
                )

        if not eligible_neighbors:
            return None

        # Select top K users among eligible neighbors.
        eligible_neighbors.sort(
            key=lambda item: item[1],
            reverse=True
        )

        selected_neighbors = eligible_neighbors[
            :self.k_neighbors
        ]

        weighted_deviation = 0.0
        similarity_sum = 0.0

        for neighbor_idx, similarity, rating in selected_neighbors:

            deviation = (
                rating - self.user_means[neighbor_idx]
            )

            weighted_deviation += (
                similarity * deviation
            )

            similarity_sum += similarity

        if similarity_sum == 0:
            return None

        predicted_rating = (
            self.user_means[user_idx]
            + weighted_deviation / similarity_sum
        )

        return float(
            np.clip(
                predicted_rating,
                self.min_rating,
                self.max_rating
            )
        )

    # def predict_rating(
    #     self,
    #     user_idx: int,
    #     movie_idx: int
    # ):
    #     """
    #     Predict an unseen movie rating using
    #     weighted deviations from neighbor means.

    #     Returns None when no suitable neighbors
    #     are available.
    #     """

    #     self._check_fitted()

    #     n_users, n_movies = self.user_item_matrix.shape

    #     if not isinstance(user_idx, (int, np.integer)):
    #         raise TypeError("user_idx must be an integer.")

    #     if not isinstance(movie_idx, (int, np.integer)):
    #         raise TypeError("movie_idx must be an integer.")

    #     if not 0 <= user_idx < n_users:
    #         raise IndexError("Invalid user index.")

    #     if not 0 <= movie_idx < n_movies:
    #         raise IndexError("Invalid movie index.")

    #     # Do not predict already-rated movies.
    #     user_row = self.user_item_matrix.getrow(user_idx)

    #     if user_row[0, movie_idx] != 0:
    #         return None

    #     neighbors = self.get_similar_users(user_idx)

    #     weighted_deviation = 0.0
    #     similarity_sum = 0.0

    #     for neighbor_idx, similarity in neighbors:

    #         neighbor_row = self.user_item_matrix.getrow(
    #             neighbor_idx
    #         )

    #         # Check whether neighbor rated this movie.
    #         position = np.searchsorted(
    #             neighbor_row.indices,
    #             movie_idx
    #         )

    #         if (
    #             position < len(neighbor_row.indices)
    #             and neighbor_row.indices[position] == movie_idx
    #         ):

    #             rating = neighbor_row.data[position]

    #             deviation = (
    #                 rating - self.user_means[neighbor_idx]
    #             )

    #             weighted_deviation += (
    #                 similarity * deviation
    #             )

    #             similarity_sum += abs(similarity)

    #     if similarity_sum == 0:
    #         return None

    #     predicted_rating = (
    #         self.user_means[user_idx]
    #         + weighted_deviation / similarity_sum
    #     )

    #     # Keep predictions within observed rating range.
    #     return float(
    #         np.clip(
    #             predicted_rating,
    #             self.min_rating,
    #             self.max_rating
    #         )
    #     )

    def debug_prediction(self, user_idx, movie_idx):
        """
        Inspect the prediction calculation using the same
        item-specific neighbor selection as predict_rating().
        """

        self._check_fitted()

        n_users, n_movies = self.user_item_matrix.shape

        if not isinstance(user_idx, (int, np.integer)):
            raise TypeError("user_idx must be an integer.")

        if not isinstance(movie_idx, (int, np.integer)):
            raise TypeError("movie_idx must be an integer.")

        if not 0 <= user_idx < n_users:
            raise IndexError("Invalid user index.")

        if not 0 <= movie_idx < n_movies:
            raise IndexError("Invalid movie index.")

        user_row = self.user_item_matrix.getrow(user_idx)

        if user_row[0, movie_idx] != 0:
            raise ValueError("Movie has already been rated by this user.")

        similarities = self.user_similarity[user_idx]

        candidate_users = np.flatnonzero(
            similarities > 0
        )

        eligible_neighbors = []

        for neighbor_idx in candidate_users:

            neighbor_row = self.user_item_matrix.getrow(
                neighbor_idx
            )

            position = np.searchsorted(
                neighbor_row.indices,
                movie_idx
            )

            if (
                position < len(neighbor_row.indices)
                and neighbor_row.indices[position] == movie_idx
            ):

                eligible_neighbors.append((
                    neighbor_idx,
                    float(similarities[neighbor_idx]),
                    float(neighbor_row.data[position])
                ))

        eligible_neighbors.sort(
            key=lambda item: item[1],
            reverse=True
        )

        selected_neighbors = eligible_neighbors[
            :self.k_neighbors
        ]

        if not selected_neighbors:
            return None

        weighted_deviation = 0.0
        similarity_sum = 0.0
        contributors = []

        for neighbor_idx, similarity, rating in selected_neighbors:

            deviation = (
                rating - self.user_means[neighbor_idx]
            )

            contribution = similarity * deviation

            weighted_deviation += contribution
            similarity_sum += similarity

            contributors.append({
                "neighbor_idx": int(neighbor_idx),
                "similarity": similarity,
                "neighbor_mean": float(
                    self.user_means[neighbor_idx]
                ),
                "rating": rating,
                "deviation": float(deviation),
                "contribution": float(contribution)
            })

        if similarity_sum == 0:
            return None

        raw_prediction = (
            self.user_means[user_idx]
            + weighted_deviation / similarity_sum
        )

        return {
            "user_mean": float(self.user_means[user_idx]),
            "weighted_deviation": float(weighted_deviation),
            "similarity_sum": float(similarity_sum),
            "eligible_neighbor_count": len(eligible_neighbors),
            "selected_neighbor_count": len(selected_neighbors),
            "raw_prediction": float(raw_prediction),
            "clipped_prediction": float(
                np.clip(
                    raw_prediction,
                    self.min_rating,
                    self.max_rating
                )
            ),
            "contributors": contributors
        }


    def recommend(
        self,
        user_idx: int,
        top_n: int = 10
    ):
        """
        Recommend top-N unseen movies using
        collaborative filtering.

        Returns a list of (movie_idx, predicted_rating).
        """

        self._check_fitted()

        if not isinstance(top_n, int) or isinstance(top_n, bool):
            raise TypeError("top_n must be an integer.")

        if top_n <= 0:
            raise ValueError("top_n must be positive.")

        if not isinstance(user_idx, (int, np.integer)):
            raise TypeError("user_idx must be an integer.")

        if not 0 <= user_idx < self.user_item_matrix.shape[0]:
            raise IndexError("Invalid user index.")

        user_row = self.user_item_matrix.getrow(user_idx)

        rated_movies = set(user_row.indices)

        recommendations = []

        for movie_idx in range(self.user_item_matrix.shape[1]):

            if movie_idx in rated_movies:
                continue

            predicted_rating = self.predict_rating(
                user_idx,
                movie_idx
            )

            if predicted_rating is not None:

                recommendations.append(
                    (movie_idx, predicted_rating)
                )

        recommendations.sort(
            key=lambda item: item[1],
            reverse=True
        )

        return recommendations[:top_n]
