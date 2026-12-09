from src.recommendation.model_persistence import ModelPersistence
from src.recommendation.recommendation_service import RecommendationService

# Save the trained pipeline
ModelPersistence.save(pipeline)

# Load it in a fresh variable
loaded_pipeline = ModelPersistence.load()

# Build the service using the loaded pipeline
service = RecommendationService(loaded_pipeline)

# Verify recommendations
recommendations = service.recommend_for_user(
    user_id=1,
    top_n=10,
)

print(recommendations)