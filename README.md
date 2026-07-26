# Credit Risk Prediction API

A production-ready machine learning API for predicting loan default risk using the Home Credit Default Risk dataset. This project demonstrates an end-to-end machine learning workflow, including data preprocessing, feature engineering, model training, experiment tracking, API deployment, database integration, containerization, and testing.

## Overview

Financial institutions use credit risk models to estimate the likelihood of a customer defaulting on a loan. This project builds a scalable machine learning pipeline that predicts the probability of loan default using customer demographic, financial, and behavioral information.

## Features

- End-to-end machine learning pipeline
- Data preprocessing and feature engineering
- Missing value handling
- Categorical encoding
- LightGBM model training
- Hyperparameter tuning
- MLflow experiment tracking
- FastAPI REST API
- PostgreSQL prediction logging
- Docker support
- Environment-based configuration
- Unit testing with Pytest

## Tech Stack

**Machine Learning**
- Python
- Pandas
- NumPy
- Scikit-learn
- LightGBM

**Backend**
- FastAPI
- Uvicorn
- Pydantic

**Database**
- PostgreSQL
- SQLAlchemy

**Experiment Tracking**
- MLflow

**DevOps**
- Docker
- Docker Compose

**Testing**
- Pytest

## Dataset

This project uses the **Home Credit Default Risk** dataset from Kaggle.

https://www.kaggle.com/competitions/home-credit-default-risk

**Target Variable**

- `TARGET = 1` — Customer defaulted on the loan
- `TARGET = 0` — Customer repaid the loan

## Project Structure

```text
credit-risk-api/
│
├── app/
│   ├── api/
│   ├── database/
│   ├── models/
│   ├── schemas/
│   ├── services/
│   ├── config.py
│   └── main.py
│
├── data/
├── models/
├── notebooks/
├── scripts/
│   ├── preprocess.py
│   ├── train.py
│   └── predict.py
│
├── tests/
│
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## Machine Learning Pipeline

```text
Raw Data
    │
    ▼
Data Cleaning
    │
    ▼
Feature Engineering
    │
    ▼
Data Preprocessing
    │
    ▼
Model Training
    │
    ▼
Model Evaluation
    │
    ▼
MLflow Tracking
    │
    ▼
Model Deployment
    │
    ▼
FastAPI Prediction API
```

## Model Training

The training pipeline includes:

- Data cleaning
- Missing value imputation
- Feature engineering
- Categorical encoding
- Train-test split
- LightGBM model training
- Hyperparameter tuning
- Cross-validation
- Model serialization

**Evaluation Metrics**

- ROC-AUC
- Precision
- Recall
- F1 Score
- Confusion Matrix

## API

**Endpoint**

```http
POST /predict
```

**Example Request**

```json
{
  "income": 180000,
  "credit_amount": 500000,
  "annuity": 22000,
  "age": 35,
  "employment_years": 8
}
```

**Example Response**

```json
{
  "default_probability": 0.137,
  "prediction": "Low Risk"
}
```

## Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/credit-risk-api.git
cd credit-risk-api
```

Create a virtual environment:

```bash
python -m venv venv
```

**Linux/macOS**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset:

```bash
pip install kaggle

kaggle competitions download -c home-credit-default-risk -p data/

cd data
unzip home-credit-default-risk.zip
cd ..
```

Train the model:

```bash
python scripts/train.py
```

Run the API:

```bash
uvicorn app.main:app --reload
```

Open the API documentation:

```
http://127.0.0.1:8000/docs
```

## Docker

Build the containers:

```bash
docker compose build
```

Run the application:

```bash
docker compose up
```

## Future Improvements

- SHAP model explainability
- CI/CD with GitHub Actions
- Kubernetes deployment
- Model drift detection
- Automated retraining pipeline

