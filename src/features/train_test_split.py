
import pandas as pd


class TemporalTrainTestSplitter:

    @staticmethod
    def split(ratings: pd.DataFrame):

        required_columns = {
            "userId",
            "movieId",
            "rating",
            "timestamp"
        }

        missing_columns = required_columns - set(ratings.columns)

        if missing_columns:
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        if ratings.empty:
            raise ValueError("Ratings dataset is empty.")

        if ratings[list(required_columns)].isnull().any().any():
            raise ValueError("Null values found in ratings.")

        if ratings.duplicated(
            subset=["userId", "movieId"]
        ).any():
            raise ValueError("Duplicate user-movie interactions found.")

        user_counts = ratings.groupby("userId").size()

        if (user_counts < 2).any():
            raise ValueError(
                "Every user must have at least two interactions."
            )

        # Deterministic ordering, including tied timestamps.
        ordered = ratings.sort_values(
            by=["userId", "timestamp", "movieId"],
            ascending=True,
            kind="mergesort"
        )

        # Select exactly one final interaction per user.
        test_indices = ordered.groupby(
            "userId",
            sort=False
        ).tail(1).index

        test = ordered.loc[test_indices]
        train = ordered.drop(index=test_indices)

        return (
            train.reset_index(drop=True),
            test.reset_index(drop=True)
        )
