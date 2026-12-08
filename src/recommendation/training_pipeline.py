
from typing import Optional

import pandas as pd

from src.features.train_test_split import TemporalTrainTestSplitter
from src.features.interaction_matrix import InteractionMatrixBuilder

from src.recommendation.collaborative_filtering import (
    UserBasedCollaborativeFiltering
)
from src.recommendation.popularity_recommender import (
    PopularityRecommender
)
from src.recommendation.content_based.content_based_pipeline import (
    ContentBasedRecommenderPipeline
)

class RecommendationTrainingPipeline:
    """
    Trains all recommendation models using MovieLens datasets.

    Training ratings:
        Used to fit collaborative and popularity models.

    Validation ratings:
        Reserved for model selection and hybrid weight tuning.

    Test ratings:
        Reserved for final evaluation.

    Content-based filtering uses movie metadata from the catalog.
    """

    def __init__(
        self,
        k_neighbors: int = 20,
        min_ratings: int = 20,
        max_features: Optional[int] = None
    ):
        self.k_neighbors = k_neighbors
        self.min_ratings = min_ratings
        self.max_features = max_features

        # Data artifacts
        self.train_ratings = None
        self.validation_ratings = None
        self.test_ratings = None

        # Interaction matrix and mappings
        self.interaction_matrix = None
        self.user_to_index = None
        self.movie_to_index = None

        self.index_to_user = None
        self.index_to_movie = None

        # Trained models
        self.collaborative_model = None
        self.popularity_model = None
        self.content_model = None

        self.is_fitted = False

    def _validate_datasets(self, datasets):

        if not isinstance(datasets, dict):
            raise TypeError("datasets must be a dictionary.")

        for name in ("ratings", "movies"):
            if name not in datasets:
                raise ValueError(
                    f"Required dataset '{name}' not found."
                )

            if not isinstance(datasets[name], pd.DataFrame):
                raise TypeError(
                    f"Dataset '{name}' must be a pandas DataFrame."
                )

            if datasets[name].empty:
                raise ValueError(
                    f"Dataset '{name}' cannot be empty."
                )

        if "tags" in datasets and not isinstance(
            datasets["tags"], pd.DataFrame
        ):
            raise TypeError(
                "Dataset 'tags' must be a pandas DataFrame."
            )

        if "movieId" not in datasets["movies"].columns:
            raise ValueError(
                "Movies dataset must contain movieId."
            )

    def fit(self, datasets):
        """
        Perform three-way temporal splitting and train
        recommendation models exclusively on training data.
        """

        self.is_fitted = False

        self._validate_datasets(datasets)

        ratings = datasets["ratings"]
        movies = datasets["movies"]
        tags = datasets.get("tags")

        print("\n========== THREE-WAY TEMPORAL SPLIT ==========")

        (
            self.train_ratings,
            self.validation_ratings,
            self.test_ratings
        ) = TemporalTrainTestSplitter.split_three_way(ratings)

        print(f"Training interactions: {len(self.train_ratings)}")
        print(
            f"Validation interactions: "
            f"{len(self.validation_ratings)}"
        )
        print(f"Testing interactions: {len(self.test_ratings)}")

        # Build interaction matrix using training data only.
        print("\n========== BUILDING INTERACTION MATRIX ==========")

        (
            self.interaction_matrix,
            self.user_to_index,
            self.movie_to_index
        ) = InteractionMatrixBuilder.build(
            self.train_ratings,
            catalog_movie_ids=movies["movieId"].unique()
        )

        self.index_to_user = {
            index: user_id
            for user_id, index in self.user_to_index.items()
        }

        self.index_to_movie = {
            index: movie_id
            for movie_id, index in self.movie_to_index.items()
        }

        print(f"Matrix shape: {self.interaction_matrix.shape}")
        print(f"Matrix interactions: {self.interaction_matrix.nnz}")

        print(
            "Matrix sparsity: "
            f"{InteractionMatrixBuilder.calculate_sparsity(self.interaction_matrix):.2f}%"
        )

        # 1. Collaborative filtering
        print(
            "\n========== TRAINING COLLABORATIVE FILTERING =========="
        )

        self.collaborative_model = UserBasedCollaborativeFiltering(
            k_neighbors=self.k_neighbors
        )

        self.collaborative_model.fit(
            self.interaction_matrix
        )

        # 2. Popularity model
        print("\n========== TRAINING POPULARITY MODEL ==========")

        self.popularity_model = PopularityRecommender(
            min_ratings=self.min_ratings
        )

        self.popularity_model.fit(
            self.train_ratings,
            movies
        )

        # 3. Content-based model
        print("\n========== TRAINING CONTENT-BASED MODEL ==========")

        content_datasets = {
            "movies": movies,
            "tags": tags
        }

        self.content_model = ContentBasedRecommenderPipeline(
            max_features=self.max_features
        )

        self.content_model.fit(content_datasets)

        self.is_fitted = True

        print("\n========== TRAINING COMPLETE ==========")

        return self


    def get_artifacts(self):

        if not self.is_fitted:
            raise RuntimeError(
                "Training pipeline must be fitted first."
            )

        return {
            "train_ratings": self.train_ratings,
            "validation_ratings": self.validation_ratings,
            "test_ratings": self.test_ratings,
            "interaction_matrix": self.interaction_matrix,
            "user_to_index": self.user_to_index,
            "movie_to_index": self.movie_to_index,
            "index_to_user": self.index_to_user,
            "index_to_movie": self.index_to_movie,
            "collaborative_model": self.collaborative_model,
            "popularity_model": self.popularity_model,
            "content_model": self.content_model
        }
