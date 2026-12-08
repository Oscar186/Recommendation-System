# Movie Recommendation System

A production-oriented movie recommendation system built using Python and machine learning engineering practices.

The project implements multiple recommendation strategies, including content-based filtering, collaborative filtering, popularity-based recommendations and a hybrid recommendation engine.

Built using the [MovieLens dataset](https://grouplens.org/datasets/movielens/), this project demonstrates the end-to-end development of a recommendation system, from data ingestion and validation to model training, evaluation, persistence and deployment preparation.

The long-term objective is to develop a reproducible, scalable and production-ready recommendation service.

---

## Project Objectives

- Build a modular and scalable recommendation pipeline.
- Implement content-based recommendation using TF-IDF and cosine similarity.
- Implement user-based collaborative filtering.
- Develop popularity-based recommendation baselines.
- Combine recommendation strategies using a hybrid engine.
- Handle new users and limited user interaction histories.
- Prevent temporal data leakage.
- Evaluate recommendation quality using ranking metrics.
- Persist trained recommendation models.
- Expose recommendations through a REST API.
- Containerize and deploy the application.
- Implement CI/CD, cloud infrastructure and monitoring.

## Technology Stack

| Area                    | Technologies                         |
|-------------------------|--------------------------------------|
| Language                | Python 3.11                          |
| Data processing         | Pandas, NumPy                        |
| Machine learning        | Scikit-learn                         |
| Similarity computation  | SciPy, cosine similarity             |
| Text feature extraction | TF-IDF                               |
| Data structures         | CSR sparse matrices                  |
| Data validation         | YAML-based data contracts            |
| Testing                 | Pytest                               |
| Version control         | Git, GitHub                          |
| Model persistence       | Joblib / Python serialization        |
| API                     | FastAPI (upcoming)                   |
| Containerization        | Docker (upcoming)                    |
| CI/CD                   | GitHub Actions (upcoming)            |
| Cloud                   | Google Cloud Platform (upcoming)     |
| Infrastructure as Code  | Terraform (upcoming)                 |
| Orchestration           | Kubernetes (upcoming)                |
| Monitoring              | To be implemented                    |

## Dataset

The project uses the MovieLens dataset.

| Dataset | Records |
|---------|---------|
| Movies  | 9,742   |
| Ratings | 100,836 |
| Tags    | 3,683   |
| Links   | 9,742   |

Dataset source: [GroupLens MovieLens](https://grouplens.org/datasets/movielens/)

The ratings dataset contains user-item interactions with user IDs, movie IDs, ratings and timestamps.

Dataset characteristics:

- 610 unique users.
- 9,742 movies.
- 100,836 user-movie interactions.
- No duplicate user-movie interaction pairs in the original dataset.
- Highly sparse user-item interaction data.

## Current Project Status

### Completed

**Data engineering**
- [x] Project repository and modular structure.
- [x] Dataset ingestion.
- [x] YAML-based data contract.
- [x] Data validation and validation reporting.
- [x] Movie, rating, tag and link preprocessing.
- [x] UTC timestamp conversion.
- [x] Tag normalization.

**Feature engineering**
- [x] Sparse user-item interaction matrix.
- [x] CSR matrix representation.
- [x] Movie metadata feature construction.
- [x] TF-IDF feature extraction.
- [x] Temporal train/validation/test splitting.
- [x] User and movie ID mappings.

**Recommendation algorithms**
- [x] Content-based filtering.
- [x] Movie similarity using cosine similarity.
- [x] User-based collaborative filtering.
- [x] Popularity-based recommendation.
- [x] Personalized user-profile recommendations.
- [x] Hybrid recommendation engine.
- [x] Dynamic recommendation weights based on user history.
- [x] Cold-start fallback handling.
- [x] Watched-movie exclusion.

**Evaluation and engineering**
- [x] Precision@K.
- [x] Recall@K.
- [x] NDCG@K.
- [x] Catalog coverage and recommendation diagnostics.
- [x] Baseline evaluation.
- [x] Hybrid evaluation.
- [x] Model persistence.
- [x] Recommendation service.
- [x] Automated unit and integration tests.
- [x] End-to-end recommendation smoke test.

**Latest test result**

```text
152 passed
0 skipped
0 failed

Execution time: 73.53 seconds
```

### Upcoming

- [ ] Analyze baseline recommendation metrics.
- [ ] Tune hybrid recommendation weights.
- [ ] Perform final evaluation on the untouched test split.
- [ ] Complete integration and persistence testing.
- [ ] Develop FastAPI recommendation endpoints.
- [ ] Add API request validation and error handling.
- [ ] Dockerize the application.
- [ ] Implement GitHub Actions CI/CD.
- [ ] Deploy on Google Cloud Platform.
- [ ] Implement Terraform infrastructure.
- [ ] Deploy using Kubernetes.
- [ ] Add application and model monitoring.
- [ ] Complete production documentation.

## Recommendation System Architecture

The recommendation engine combines three recommendation strategies.

### 1. Content-Based Filtering

Uses movie metadata, genres and tags to identify movies with similar content.

Implementation:
- Movie feature construction.
- TF-IDF vectorization.
- Cosine similarity.
- Similar movie retrieval.

The model can recommend movies based on the content of a selected movie.

### 2. Collaborative Filtering

Uses user-item rating interactions to identify similar users and generate recommendations.

Implementation:
- User-item interaction matrix.
- User similarity computation.
- Neighborhood-based collaborative filtering.
- Rating prediction.
- Top-N recommendation generation.

The collaborative model uses historical user preferences to identify potentially interesting movies.

### 3. Popularity-Based Recommendation

Provides recommendations using rating statistics and Bayesian popularity scoring.

This model serves as a baseline and supports fallback recommendations when personalized recommendation history is unavailable.

### 4. Hybrid Recommendation Engine

Combines:

- Content-based recommendation scores.
- Collaborative recommendation scores.
- Popularity recommendation scores.

The hybrid engine uses configurable weights and adjusts recommendation behavior according to available user history.

The goal is to combine the