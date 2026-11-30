# from src.preprocessing.data_preprocessing import DataPreprocessor
# from src.data.ingestion import DataIngestion

# ingestion = DataIngestion("data/raw")

# datasets = ingestion.load_all({
#     "movies": {"file": "movies.csv"},
#     "ratings": {"file": "ratings.csv"},
#     "tags": {"file": "tags.csv"},
#     "links": {"file": "links.csv"}
# })

# preprocessor = DataPreprocessor()

# processed = preprocessor.preprocess_all(datasets)

# for name, df in processed.items():
#     print(f"\n{name}")
#     print(df.head())
#     print(df.dtypes)

from src.features.interaction_matrix import InteractionMatrixBuilder

matrix, user_map, movie_map = InteractionMatrixBuilder.build(
    processed["ratings"],
    catalog_movie_ids=processed["movies"]["movieId"]
)

print("Matrix shape:", matrix.shape)
print("Observed interactions:", matrix.nnz)
print("Sparsity:", InteractionMatrixBuilder.calculate_sparsity(matrix))
print("Matrix type:", type(matrix))
print("Data type:", matrix.dtype)