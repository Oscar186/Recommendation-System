
import pandas as pd


class TemporalTrainTestSplitter:
    """Deterministic temporal splitting for user-movie interactions."""

    REQUIRED_COLUMNS = {
        "userId",
        "movieId",
        "rating",
        "timestamp",
    }

    @classmethod
    def _validate(cls, ratings, min_interactions):
        if not isinstance(ratings, pd.DataFrame):
            raise TypeError("ratings must be a pandas DataFrame.")

        missing_columns = cls.REQUIRED_COLUMNS - set(ratings.columns)

        if missing_columns:
            raise ValueError(f"Missing columns: {missing_columns}")

        if ratings.empty:
            raise ValueError("Ratings dataset is empty.")

        if ratings[list(cls.REQUIRED_COLUMNS)].isnull().any().any():
            raise ValueError("Null values found in ratings.")

        if ratings.duplicated(
            subset=["userId", "movieId"]
        ).any():
            raise ValueError("Duplicate user-movie interactions found.")

        user_counts = ratings.groupby("userId").size()

        if (user_counts < min_interactions).any():
            raise ValueError(
                f"Every user must have at least "
                f"{min_interactions} interactions."
            )

    @staticmethod
    def _sort(ratings):
        # movieId deterministically breaks timestamp ties.
        return ratings.sort_values(
            by=["userId", "timestamp", "movieId"],
            ascending=True,
            kind="mergesort",
        )

    @classmethod
    def split(cls, ratings: pd.DataFrame):
        """Keep the original train/test split behavior."""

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
        Split each user's interactions chronologically:

        - Earlier interactions -> train
        - Second-latest interaction -> validation
        - Latest interaction -> test
        """

        cls._validate(ratings, min_interactions=3)

        ordered = cls._sort(ratings)

        # Latest interaction for each user.
        test_indices = ordered.groupby(
            "userId", sort=False
        ).tail(1).index

        test = ordered.loc[test_indices]

        remaining = ordered.drop(index=test_indices)

        # Second-latest interaction for each user.
        validation_indices = remaining.groupby(
            "userId", sort=False
        ).tail(1).index

        validation = remaining.loc[validation_indices]

        train = remaining.drop(index=validation_indices)

        return (
            train.reset_index(drop=True),
            validation.reset_index(drop=True),
            test.reset_index(drop=True),
        )
