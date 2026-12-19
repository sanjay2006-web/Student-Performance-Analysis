# Project Architecture

## 1. Overview

Student Performance Analysis & Academic Insights is structured as a modular Python Data Science application.

The architecture separates data processing, analysis, visualization, machine learning, testing, and dashboard functionality.

## 2. Architecture Flow

```text
              UCI STUDENT DATASET
                       |
                       v
                 RAW DATA
                       |
                       v
             DATA PREPROCESSING
                       |
                       v
              CLEANED DATASETS
                       |
              +--------+--------+
              |                 |
              v                 v
        EXPLORATORY         STATISTICAL
        DATA ANALYSIS       ANALYSIS
              |                 |
              +--------+--------+
                       |
                       v
              ADVANCED VISUALIZATION
                       |
                       v
               FEATURE SELECTION
                       |
                       v
              MACHINE LEARNING
                       |
             +---------+---------+
             |         |         |
             v         v         v
          LINEAR    RANDOM    GRADIENT
        REGRESSION  FOREST   BOOSTING
             |         |         |
             +---------+---------+
                       |
                       v
              MODEL EVALUATION
                       |
                       v
               SAVED MODELS
                       |
                       v
              STREAMLIT DASHBOARD
                       |
             +---------+---------+
             |                   |
             v                   v
        ANALYTICS             PREDICTION
             |                   |
             +---------+---------+
                       |
                       v
                USER INTERFACE
```

## 3. Main Modules

### Data

Contains the raw and processed student datasets.

### Analysis

Contains exploratory data analysis and statistical analysis scripts.

### Visualization

Contains scripts responsible for producing academic and statistical visualizations.

### Models

Contains machine learning implementation and saved trained models.

### Dashboard

Contains the Streamlit application, chart components, and prediction history functionality.

### Tests

Contains automated dataset, model, prediction, and integration tests.

### Reports

Contains generated charts, analytical exports, and model evaluation results.

## 4. Machine Learning Pipeline

The modelling workflow consists of:

1. Dataset loading.
2. Target validation.
3. Feature selection.
4. Exclusion of target-derived features.
5. Train-test splitting.
6. Preprocessing pipeline creation.
7. Model training.
8. Cross-validation and hyperparameter tuning.
9. Model evaluation.
10. Model serialization.

## 5. Dashboard Architecture

The dashboard loads processed datasets and saved model artifacts.

Users can:

- Explore academic performance.
- Compare machine learning results.
- Enter student characteristics.
- Obtain estimated final grades.
- Review prediction history.
- Export prediction records.

## 6. Reproducibility

The project uses a fixed random seed in its initial machine learning experiments.

Dependencies are recorded in requirements files.

Dataset sources and model limitations are documented separately.