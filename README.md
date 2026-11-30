# Movie Recommendation System

A production-oriented movie recommendation system built with Python, designed to demonstrate the complete machine learning engineering workflow — from data ingestion and validation to recommendation algorithms, model evaluation, API development, containerization and cloud deployment.

The project uses the [MovieLens dataset](https://grouplens.org/datasets/movielens/) and is being developed with an emphasis on clean architecture, reproducibility, testing and production readiness.

## Project Objectives

- Build a scalable movie recommendation pipeline.
- Implement content-based and collaborative filtering approaches.
- Understand and handle sparse user-item interactions.
- Prevent data leakage through appropriate train/test splitting.
- Evaluate recommendation quality using ranking metrics.
- Expose recommendations through a REST API.
- Containerize and deploy the application.
- Implement monitoring and infrastructure automation.

## Technology Stack

| Area                   | Technologies                         |
|------------------------|--------------------------------------|
| Language               | Python 3.11                          |
| Data processing        | Pandas, NumPy                        |
| Machine learning       | Scikit-learn, SciPy                  |
| Data validation        | Python, YAML-based data contracts    |
| Testing                | Pytest                               |
| Version control        | Git, GitHub                          |
| API                    | FastAPI *(planned)*                  |
| Containerization       | Docker *(planned)*                   |
| CI/CD                  | GitHub Actions *(planned)*           |
| Cloud                  | Google Cloud Platform *(planned)*    |
| Infrastructure as Code | Terraform *(planned)*                |
| Orchestration          | Kubernetes *(planned)*               |
| Monitoring             | To be selected during implementation |

## Dataset

The project uses the MovieLens dataset.

| Dataset | Records  |
|---------|----------|
| Movies  | 9,742    |
| Ratings | 100,836  |
| Tags    | 3,683    |
| Links   | 9,742    |

The ratings dataset contains user-item interactions, including user IDs, movie IDs, ratings and timestamps.

## Current Project Status

### Completed

- [x] Project repository and folder structure
- [x] Dataset ingestion
- [x] YAML-based data contract
- [x] Data validation
- [x] Validation report generation
- [x] Movie data preprocessing
- [x] Rating timestamp conversion to UTC
- [x] Tag normalization
- [x] Unit tests for preprocessing
- [x] Sparse user-item interaction matrix
- [x] Interaction matrix tests
- [x] Matrix sparsity calculation
- [x] Chronological per-user train/test split
- [x] Temporal split tests
- [x] Dataset-level verification scripts

### In Progress / Upcoming

- [ ] Refine temporal split to handle tied latest timestamps
- [ ] Popularity-based recommendation baseline
- [ ] Content-based recommendation
- [ ] Collaborative filtering
- [ ] Recommendation evaluation
- [ ] Hybrid recommendation strategy
- [ ] Recommendation API
- [ ] Docker and CI/CD
- [ ] GCP deployment
- [ ] Terraform infrastructure
- [ ] Kubernetes deployment
- [ ] Monitoring and final documentation

## Repository Structure

```text
Recommendation_System/
│
├── artifacts/
│
├── configs/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── linux-lab/
│
├── notebooks/
│
├── scripts/
│   ├── test_interaction_matrix.py
│   └── test_temporal_split.py
│
├── src/
│   ├── configs/
│   │   └── data_contract.yaml
│   │
│   ├── data/
│   │   ├── ingestion.py
│   │   ├── pipeline.py
│   │   └── validation.py
│   │
│   ├── features/
│   │   ├── interaction_matrix.py
│   │   └── train_test_split.py
│   │
│   ├── preprocessing/
│   │   └── data_preprocessor.py
│   │
│   └── utils/
│       └── logger.py
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_interaction_matrix.py
│   └── test_train_test_split.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

*The structure above reflects the current project layout; update it as additional modules are introduced.*

## Pipeline Architecture

The current data preparation workflow:

```text
MovieLens Dataset
       |
       v
Data Ingestion
       |
       v
Data Validation
       |
       v
Data Preprocessing
       |
       v
Temporal Train/Test Split
       |
       +----------------------+
       |                      |
       v                      v
Training Interactions     Test Interactions
       |
       v
User-Item Interaction Matrix
       |
       v
Recommendation Algorithms
       |
       v
Recommendation Evaluation
       |
       v
API and Deployment
```

The training interaction matrix must be built from training data only. The test interactions are reserved for evaluation to avoid information leakage.

## Implemented Components

### 1. Data Ingestion

The ingestion module loads the MovieLens CSV datasets and performs basic checks:

- Verify that the expected files exist.
- Load CSV data into Pandas DataFrames.
- Reject empty datasets.
- Report the dimensions of loaded datasets.

### 2. Data Validation

A YAML-based data contract defines the expected dataset structure and rules.

Validation covers:

- Required columns and data types.
- Primary-key uniqueness.
- Null and non-empty value constraints.
- Positive identifiers.
- Rating range and valid rating increments.
- Relationships between movie IDs across datasets.
- Configurable metadata checks.

The validation pipeline also generates a report of detected issues.

### 3. Data Preprocessing

The preprocessing module prepares each dataset for downstream feature engineering.

**Movies**
- Extract release year from movie titles.
- Preserve the original title.
- Create normalized titles.
- Convert genre strings into lists.

**Ratings**
- Preserve the original rating information.
- Convert Unix timestamps into UTC datetime values.

**Tags**
- Normalize tag text for consistent processing.

**Links**
- Preserve movie-to-external-database identifiers.

### 4. User-Item Interaction Matrix

The interaction matrix module converts rating records into a sparse user-item matrix using SciPy CSR format.

Current dataset report:

| Metric                      | Result               |
|-----------------------------|----------------------|
| Users                       | 610                  |
| Movies                      | 9,742                |
| Observed interactions       | 100,836              |
| Matrix shape                | 610 × 9,742          |
| Matrix format               | CSR                  |
| Matrix data type            | float32              |
| Sparsity                    | Approximately 98.3%  |

A sparse matrix is appropriate because most users have rated only a small fraction of the available movies.

An absent interaction means that a user has not rated a movie. It must not automatically be interpreted as a negative rating.

### 5. Temporal Train/Test Split

The current splitter sorts interactions chronologically for each user and holds out the latest interaction for testing.

Current dataset report:

| Metric                | Result  |
|-----------------------|---------|
| Original interactions | 100,836 |
| Training interactions | 100,226 |
| Testing interactions  | 610     |
| Training users        | 610     |
| Testing users         | 610     |

The split is designed to simulate predicting a user's future interaction using earlier interactions.

**Evaluation limitation:** the current implementation holds out one row per user. Multiple interactions with the same latest timestamp need to be handled together to avoid timestamp-level leakage. This refinement is planned before final model evaluation.

## Installation and Setup

### Prerequisites

- Python 3.11
- Git
- VS Code or another Python IDE

### Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Recommendation_System
```

### Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
py -m pip install --upgrade pip
pip install -r requirements.txt
```

### Dataset setup

Download the MovieLens dataset and place the CSV files in:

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

Do not commit large raw datasets or virtual-environment folders to Git.

## Running the Project

### Run the interaction matrix verification

```bash
py -m scripts.test_interaction_matrix
```

### Run the temporal split verification

```bash
py -m scripts.test_temporal_split
```

### Run the test suite

```bash
py -m pytest -v
```

## Testing Strategy

Pytest is used to verify the individual components.

Current test coverage includes:

- Movie, rating, tag and link preprocessing.
- Combined preprocessing workflow.
- Interaction matrix dimensions and values.
- Matrix sparsity calculation.
- Duplicate interaction handling.
- Empty dataset handling.
- Temporal split sizes and chronological ordering.
- User representation in training and test sets.

Tests should be run after every significant implementation change.


## Engineering Principles

This project follows these principles:

1. Modular and maintainable code.
2. Separation of ingestion, validation, preprocessing and feature engineering.
3. Configuration-driven validation.
4. Reproducible data preparation.
5. Unit testing for critical components.
6. Prevention of data leakage.
7. Version control for implementation milestones.
8. Deployment and operational readiness.

## Future Enhancements

- Popularity-based recommendation baseline.
- Content-based filtering using movie metadata.
- Collaborative filtering using user-item interactions.
- Matrix factorization and latent-factor models.
- Hybrid recommendation system.
- Cold-start handling for new users and movies.
- Top-N recommendation evaluation using ranking metrics.
- REST API for serving recommendations.
- Docker-based deployment.
- CI/CD automation.
- Cloud infrastructure and monitoring.

## Author

Developed as a hands-on Machine Learning Engineering and MLOps project to demonstrate practical skills in data engineering, recommendation algorithms, software testing, APIs, cloud deployment and production operations.