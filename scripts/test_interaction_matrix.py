from src.data.ingestion import DataIngestion
from src.preprocessing.data_preprocessing import DataPreprocessor
from src.features.interaction_matrix import InteractionMatrixBuilder


# Step 1: Load datasets
ingestion = DataIngestion("data/raw")

datasets = ingestion.load_all({
    "movies": {"file": "movies.csv"},
    "ratings": {"file": "ratings.csv"},
    "tags": {"file": "tags.csv"},
    "links": {"file": "links.csv"}
})

# Step 2: Preprocess datasets
preprocessor = DataPreprocessor()
processed = preprocessor.preprocess_all(datasets)

# Step 3: Build interaction matrix
matrix, user_map, movie_map = InteractionMatrixBuilder.build(
    processed["ratings"],
    catalog_movie_ids=processed["movies"]["movieId"]
)

# Step 4: Display results
print("\n========== INTERACTION MATRIX REPORT ==========")

print("Matrix shape:", matrix.shape)
print("Observed interactions:", matrix.nnz)

print(
    "Sparsity:",
    round(
        InteractionMatrixBuilder.calculate_sparsity(matrix),
        2
    ),
    "%"
)

print("Matrix type:", type(matrix))
print("Data type:", matrix.dtype)

print("Total users:", len(user_map))
print("Total movies:", len(movie_map))