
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

        # Every user must have at least two interactions
        user_counts = ratings.groupby("userId").size()

        if (user_counts < 2).any():
            raise ValueError(
                "Every user must have at least two interactions."
            )

        # Sort chronologically for each user.
        # movieId provides deterministic ordering when timestamps tie.
        ordered = ratings.sort_values(
            by=["userId", "timestamp", "movieId"],
            ascending=True,
            kind="mergesort"
        )

        # Hold out the latest interaction of each user
        latest_timestamp = ordered.groupby(
            "userId"
        )["timestamp"].transform("max")

        test = ordered[
            ordered["timestamp"] == latest_timestamp]

        # All earlier interactions become training data
        train = ordered.drop(index=test.index)

        return (
            train.reset_index(drop=True),
            test.reset_index(drop=True)
        )
