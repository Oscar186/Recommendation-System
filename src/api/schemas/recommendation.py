
from pydantic import BaseModel, Field


class RecommendationItem(BaseModel):
    movieId: int = Field(description="Original MovieLens movie ID")
    title: str
    score: float
    source: str


class RecommendationResponse(BaseModel):
    request_type: str
    count: int
    recommendations: list[RecommendationItem]
