# Movie Recommendation System

A production-oriented movie recommendation system built with Python, demonstrating an end-to-end Machine Learning Engineering and MLOps workflow — from data ingestion and validation to recommendation algorithms, model evaluation, API development and deployment preparation.

The project uses the [MovieLens Latest Small dataset](https://grouplens.org/datasets/movielens/) and follows modular architecture, reproducible training, automated testing and production-oriented engineering practices.

## Project Objectives

- Build a modular movie recommendation pipeline.
- Implement content-based and collaborative filtering.
- Develop a popularity-based recommendation baseline.
- Handle sparse user-item interactions.
- Prevent temporal data leakage.
- Evaluate recommendation quality using ranking metrics.
- Persist trained recommendation models.
- Expose recommendations through a REST API.
- Containerize and deploy the application.
- Implement CI/CD, monitoring and infrastructure automation.

## Technology Stack

| Area                    | Technologies                          |
|-------------------------|---------------------------------------|
| Language                | Python 3.11                           |
| Data processing         | Pandas, NumPy                         |
| Machine learning        | Scikit-learn, SciPy                   |
| Feature engineering     | TF-IDF, sparse matrices               |
| Data validation         | YAML-based data contracts             |
| Model persistence       | Joblib                                |
| Testing                 | Pytest                                |
| API                     | FastAPI, Uvicorn                      |
| Version control         | Git, GitHub                           |
| Containerization        | Docker (upcoming)                     |
| CI/CD                   | GitHub Actions (upcoming)             |
| Cloud                   | Google Cloud Platform (upcoming)      |
| Infrastructure as Code  | Terraform (upcoming)                  |
| Orchestration           | Kubernetes (upcoming)                 |
| Monitoring              | To be selected                        |

## Dataset

The project uses the MovieLens Latest Small dataset.

| Dataset  | Records |
|----------|---------|
| Movies   | 9,742   |
| Ratings  | 100,836 |
| Tags     | 3,683   |
| Links    | 9,742   |

Source: https://grouplens.org/datasets/movielens/

## Implemented Components

### 1. Data Ingestion and Validation

- CSV dataset ingestion.
- YAML-based data contracts.
- Required column and datatype validation.
- Primary-key uniqueness checks.
- Null and invalid-value detection.
- Dataset relationship validation.
- Validation report generation.

### 2. Data Preprocessing

- Movie title normalization.
- Release-year extraction.
- Genre processing.
- Rating timestamp conversion to UTC.
- Tag normalization.
- Movie metadata preparation.

### 3. User-Item Interaction Matrix

Implemented a sparse interaction matrix using SciPy CSR format.

| Metric        | Result              |
|---------------|---------------------|
| Users         | 610                 |
| Movies        | 9,742               |
| Interactions  | 100,836             |
| Matrix shape  | 610 × 9,742         |
| Matrix format | CSR                 |
| Data type     | float32             |
| Sparsity      | Approximately 98.3% |

### 4. Temporal Data Splitting

Implemented chronological per-user splitting with separate training, validation and testing datasets.

Latest training run:

| Dataset    | Interactions |
|------------|--------------|
| Training   | 99,616       |
| Validation | 610          |
| Testing    | 610          |
| Total      | 100,836      |

### 5. Recommendation Algorithms

**Content-Based Filtering**
- Movie feature construction using genres and tags.
- TF-IDF vectorization.
- Cosine similarity.
- Similar-movie recommendations.

**Collaborative Filtering**
- User-item interaction matrix.
- User-based collaborative filtering.
- Similar-user discovery.
- Weighted rating prediction.
- Watched-movie exclusion.
- Rating-bound validation.

**Popularity-Based Filtering**
- Bayesian popularity scoring.
- Minimum rating threshold.
- Training-data-based popularity calculation.
- Top popular movie recommendations.

### 6. Recommendation Training Pipeline

Implemented an integrated training pipeline that:

- Performs temporal three-way splitting.
- Builds the interaction matrix.
- Trains content-based filtering.
- Trains collaborative filtering.
- Trains the popularity model.
- Maintains movie and user mappings.
- Exposes trained model artifacts.

### 7. Model Persistence

- Serialized the fitted recommendation pipeline using Joblib.
- Saved the artifact at `models/recommendation_pipeline.joblib`.
- Verified successful model loading.

Latest artifact size: approximately 11.11 MB.

### 8. FastAPI Recommendation Service

Implemented a FastAPI application with model initialization during application startup.

Verified functionality:

- User-based recommendations.
- Movie-based recommendations.
- Popular movie recommendations.
- Health endpoint.
- Liveness endpoint.
- Readiness endpoint.

API documentation:

`http://127.0.0.1:8000/docs`

## Current Project Status

### Completed

- [x] Project structure and configuration
- [x] Data ingestion
- [x] YAML-based data contracts
- [x] Data validation and reporting
- [x] Data preprocessing
- [x] Sparse interaction matrix
- [x] Temporal train/validation/test splitting
- [x] Content-based filtering
- [x] Collaborative filtering
- [x] Popularity-based recommendation
- [x] Recommendation training pipeline
- [x] Model persistence and loading
- [x] FastAPI application
- [x] User recommendation endpoint
- [x] Movie recommendation endpoint
- [x] Popular movie endpoint
- [x] Health, live and ready endpoints
- [x] API smoke testing

### Upcoming

- [ ] Docker containerization
- [ ] GitHub Actions CI/CD
- [ ] GCP deployment
- [ ] Terraform infrastructure
- [ ] Kubernetes deployment
- [ ] Monitoring and logging improvements

## Repository Structure

The repository is organized into modular components:

```text
Recommendation_System/
│
├── configs/
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── recommendation_pipeline.joblib
│
├── scripts/
├── src/
│   ├── api/
│   │   ├── routes/
│   │   ├── config.py
│   │   └── main.py
│   │
│   ├── data/
│   ├── features/
│   ├── preprocessing/
│   ├── recommendation/
│   ├── evaluation/
│   └── utils/
│
├── tests/
├── train_recommendation_pipeline.py
├── pytest.ini
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

### Prerequisites

- Python 3.11
- Git
- VS Code or another Python IDE

### Clone repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Recommendation_System
```

### Create virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Dataset setup

Download MovieLens Latest Small and extract the CSV files into:

```text
data/raw/
```

Expected files:

```text
movies.csv
ratings.csv
tags.csv
links.csv
```

### Train the recommendation pipeline

```bash
python train_recommendation_pipeline.py
```

The fitted model is saved to:

```text
models/recommendation_pipeline.joblib
```

### Start the API

```bash
uvicorn src.api.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

### Run tests

```bash
python -m pytest -v
```

## Engineering Principles

1. Modular architecture.
2. Separation of concerns.
3. Reproducible model training.
4. Data validation and quality checks.
5. Prevention of data leakage.
6. Unit and integration testing.
7. Model persistence and loading.
8. API-based model serving.
9. Version-controlled development.
10. Production-oriented deployment practices.

## Future Enhancements

- Hybrid recommendation strategy.
- Advanced ranking evaluation.
- Docker deployment.
- CI/CD automation.
- GCP deployment.
- Terraform infrastructure.
- Kubernetes orchestration.
- Model and API monitoring.

## Author

Developed as a hands-on Machine Learning Engineering and MLOps project demonstrating practical skills in data engineering, recommendation algorithms, software testing, API development, cloud deployment and production operations.