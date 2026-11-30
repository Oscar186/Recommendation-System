
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix


class InteractionMatrixBuilder:

    @staticmethod
    def build(ratings: pd.DataFrame, catalog_movie_ids=None):

        required_columns = {"userId", "movieId", "rating"}

        if not required_columns.issubset(ratings.columns):
            raise ValueError(
                f"Missing columns: {required_columns - set(ratings.columns)}"
            )

        if ratings.empty:
            raise ValueError("Ratings dataset is empty.")

        if ratings[list(required_columns)].isnull().any().any():
            raise ValueError("Null values found in interaction data.")

        if ratings.duplicated(
            subset=["userId", "movieId"]
        ).any():
            raise ValueError("Duplicate user-movie interactions found.")

        # Create mappings between original IDs and matrix indices
        user_ids = np.sort(ratings["userId"].unique())
        movie_ids = np.sort(ratings["movieId"].unique())

        if catalog_movie_ids is not None:
            movie_ids = np.sort(
                np.union1d(
                    ratings["movieId"].unique(),
                    catalog_movie_ids
                )
            )
        else:
            movie_ids = np.sort(ratings["movieId"].unique())

        user_to_index = {
            user_id: index
            for index, user_id in enumerate(user_ids)
        }

        movie_to_index = {
            movie_id: index
            for index, movie_id in enumerate(movie_ids)
        }

        # Convert original IDs into matrix indices
        row_indices = ratings["userId"].map(
            user_to_index
        ).to_numpy()

        column_indices = ratings["movieId"].map(
            movie_to_index
        ).to_numpy()

        values = ratings["rating"].to_numpy(
            dtype=np.float32
        )

        # Construct sparse user-item matrix
        interaction_matrix = csr_matrix(
            (
                values,
                (row_indices, column_indices)
            ),
            shape=(
                len(user_ids),
                len(movie_ids)
            ),
            dtype=np.float32
        )

        return (
            interaction_matrix,
            user_to_index,
            movie_to_index
        )

    @staticmethod
    def calculate_sparsity(matrix):

        total_possible = matrix.shape[0] * matrix.shape[1]

        if total_possible == 0:
            raise ValueError("Interaction matrix has no dimensions.")

        observed = matrix.nnz

        sparsity = (
            1 - observed / total_possible
        ) * 100

        return sparsity
