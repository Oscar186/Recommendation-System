
import pandas as pd


class TemporalTrainTestSplitter:
    """Deterministic temporal splitting utilities."""

    REQUIRED_COLUMNS = {
        "userId",
        "movieId",
        "rating",
        "timestamp",
    }

    @classmethod
    def _validate(cls, ratings: pd.DataFrame, min_interactions: int):
        if not isinstance(ratings, pd.DataFrame):
            raise TypeError("ratings must be a pandas DataFrame.")

        missing = cls.REQUIRED_COLUMNS - set(ratings.columns)

        if missing:
            raise ValueError(f"Missing columns: {missing}")

        if ratings.empty:
            raise ValueError("Ratings dataset is empty.")

        if ratings[list(cls.REQUIRED_COLUMNS)].isnull().any().any():
            raise ValueError("Null values found in ratings.")

        if ratings.duplicated(
            subset=["userId", "movieId"]
        ).any():
            raise ValueError(
                "Duplicate user-movie interactions found."
            )

        user_counts = ratings.groupby("userId").size()

        if (user_counts < min_interactions).any():
            raise ValueError(
                f"Every user must have at least "
                f"{min_interactions} interactions."
            )

    @staticmethod
    def _sort(ratings: pd.DataFrame) -> pd.DataFrame:
        return ratings.sort_values(
            by=["userId", "timestamp", "movieId"],
            ascending=True,
            kind="mergesort",
        )

    @classmethod
    def split(cls, ratings: pd.DataFrame):
        """
        Original temporal train/test split.

        Holds out the latest interaction per user.
        """

        cls._validate(ratings, min_interactions=2)

        ordered = cls._sort(ratings)

        test_indices = ordered.groupby(
            "userId", sort=False
        ).tail(1).index

        test = ordered.loc[test_indices]

        train = ordered.drop(index=test_indices)

        return (
            train.reset_index(drop=True),
            test.reset_index(drop=True),
        )

    @classmethod
    def split_three_way(cls, ratings: pd.DataFrame):
        """
        Three-way temporal split.

        Earlier interactions -> Training
        Second-latest interaction -> Validation
        Latest interaction -> Testing
        """

        cls._validate(ratings, min_interactions=3)

        ordered = cls._sort(ratings)

        # Hold out the final two interactions per user.
        holdouts = ordered.groupby(
            "userId", sort=False
        ).tail(2)

        # Second-latest interaction becomes validation.
        validation_indices = holdouts.groupby(
            "userId", sort=False
        ).head(1).index

        # Latest interaction becomes test.
        test_indices = holdouts.groupby(
            "userId", sort=False
        ).tail(1).index

        train = ordered.drop(
            index=validation_indices.union(test_indices)
        )

        validation = ordered.loc[validation_indices]

        test = ordered.loc[test_indices]

        return (
            train.reset_index(drop=True),
            validation.reset_index(drop=True),
            test.reset_index(drop=True),
        )
