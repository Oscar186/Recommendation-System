from src.data.ingestion import DataIngestion
from src.features.train_test_split import TemporalTrainTestSplitter

ingestion = DataIngestion("data/raw")

datasets = ingestion.load_all({
    "ratings": {"file": "ratings.csv"}
})

ratings = datasets["ratings"]

train, test = TemporalTrainTestSplitter.split(ratings)

print("\n========== TEMPORAL SPLIT REPORT ==========")

print("Original interactions:", len(ratings))
print("Training interactions:", len(train))
print("Testing interactions:", len(test))

print("Training users:", train["userId"].nunique())
print("Testing users:", test["userId"].nunique())

print(
    "Latest training timestamp:",
    train["timestamp"].max()
)

print(
    "Latest testing timestamp:",
    test["timestamp"].max()
)