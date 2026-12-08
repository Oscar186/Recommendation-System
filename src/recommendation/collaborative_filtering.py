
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


    def recommend(self,user_idx: int,top_n: int = 10):
        """
        Recommend top-N unseen movies using vectorized
        user-based collaborative filtering.

        Preserves item-specific top-K neighbor selection.

        Returns:
            List of (movie_idx, predicted_rating).
        """

        self._check_fitted()

        if not isinstance(top_n, int) or isinstance(top_n, bool):
            raise TypeError("top_n must be an integer.")

        if top_n <= 0:
            raise ValueError("top_n must be positive.")

        if not isinstance(user_idx, (int, np.integer)):
            raise TypeError("user_idx must be an integer.")

        n_users, n_movies = self.user_item_matrix.shape

        if not 0 <= user_idx < n_users:
            raise IndexError("Invalid user index.")

        # Get target user's watched movies.
        user_row = self.user_item_matrix.getrow(user_idx)

        rated_mask = np.zeros(n_movies, dtype=bool)
        rated_mask[user_row.indices] = True

        # Get positively similar users.
        similarities = self.user_similarity[user_idx]

        candidate_users = np.flatnonzero(
            similarities > 0
        )

        if len(candidate_users) == 0:
            return []

        # Sort by descending similarity.
        # Preserve ascending user index for similarity ties,
        # matching the original stable sorting behavior.
        neighbor_order = np.lexsort(
            (
                candidate_users,
                -similarities[candidate_users]
            )
        )

        sorted_neighbors = candidate_users[neighbor_order]

        # Accumulate contributions for all movies.
        weighted_deviations = np.zeros(
            n_movies,
            dtype=np.float64
        )

        similarity_sums = np.zeros(
            n_movies,
            dtype=np.float64
        )

        contributor_counts = np.zeros(
            n_movies,
            dtype=np.int32
        )

        # Process each neighbor once.
        for neighbor_idx in sorted_neighbors:

            similarity = similarities[neighbor_idx]

            neighbor_row = self.user_item_matrix.getrow(
                neighbor_idx
            )

            movie_indices = neighbor_row.indices
            ratings = neighbor_row.data

            # Only unseen movies with fewer than K
            # eligible contributors can receive this neighbor.
            eligible_mask = (
                (~rated_mask[movie_indices])
                &
                (
                    contributor_counts[movie_indices]
                    < self.k_neighbors
                )
            )

            eligible_movies = movie_indices[eligible_mask]
            eligible_ratings = ratings[eligible_mask]

            if len(eligible_movies) == 0:
                continue

            # Calculate rating deviations.
            deviations = (
                eligible_ratings
                - self.user_means[neighbor_idx]
            )

            # Vectorized weighted accumulation.
            weighted_deviations[eligible_movies] += (
                similarity * deviations
            )

            similarity_sums[eligible_movies] += similarity

            contributor_counts[eligible_movies] += 1

        # Movies with at least one eligible neighbor.
        valid_movies = np.flatnonzero(
            similarity_sums > 0
        )

        if len(valid_movies) == 0:
            return []

        # Calculate predicted ratings.
        predictions = (
            self.user_means[user_idx]
            +
            weighted_deviations[valid_movies]
            / similarity_sums[valid_movies]
        )

        # Keep predictions within observed rating range.
        predictions = np.clip(
            predictions,
            self.min_rating,
            self.max_rating
        )

        # Stable descending sort.
        ranking = np.argsort(
            -predictions,
            kind="stable"
        )[:top_n]

        return [
            (
                int(valid_movies[position]),
                float(predictions[position])
            )
            for position in ranking
        ]