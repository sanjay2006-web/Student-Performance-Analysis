# Student Performance Analysis & Academic Insights

An end-to-end Data Science and Machine Learning project that explores student academic performance, identifies patterns in study habits and demographics, and predicts final examination grades using machine learning.

The project includes exploratory data analysis, statistical testing, data preprocessing, predictive modelling, interactive visualizations, and a Streamlit dashboard.

---

## Project Overview

This project analyses student performance data from two Portuguese schools.

It explores academic results and relationships between student characteristics, study habits, attendance, family background, and final examination grades.

Three machine learning algorithms are evaluated:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

Two prediction experiments are conducted:

1. Early Prediction: Predict final grade without previous examination grades.
2. Late Prediction: Predict final grade using previous examination grades G1 and G2.

The prediction target is G3, the final examination grade.

---

## Key Features

### Data Science

- Real-world dataset analysis
- Data quality assessment
- Missing-value handling
- Duplicate detection
- Outlier analysis
- Feature engineering
- Statistical hypothesis testing
- Correlation analysis

### Machine Learning

- Linear Regression
- Random Forest
- Gradient Boosting
- Cross-validation
- Hyperparameter tuning
- MAE evaluation
- RMSE evaluation
- R² evaluation
- Early and late prediction experiments

### Interactive Dashboard

- Academic performance overview
- Student demographic analysis
- Study habits analysis
- Attendance analytics
- Family background analysis
- Machine learning comparison
- Interactive grade prediction
- Prediction history
- CSV export

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Dashboard | Streamlit |
| Model Storage | Joblib |
| Testing | Pytest |
| Version Control | Git, GitHub |

---

## Project Structure

```text
01_Student_Performance_Analysis/
│
├── dashboard/
│   ├── app.py
│   ├── components/
│   ├── assets/
│   └── prediction_history/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── src/
│   └── student_performance/
│       ├── analysis/
│       ├── data/
│       ├── visualization/
│       └── models/
│           └── saved_models/
│
├── reports/
│   ├── exports/
│   └── figures/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── validation/
│
├── docs/
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Dataset

Source: UCI Machine Learning Repository

Dataset: Student Performance

Official dataset page:

https://archive.ics.uci.edu/dataset/320/student+performance

Download:

https://archive.ics.uci.edu/static/public/320/student+performance.zip

The dataset contains student achievement information for Mathematics and Portuguese language courses.

### Dataset files

- student-mat.csv
- student-por.csv

The original CSV files use semicolon delimiters.

### Important

The dataset is not included in this GitHub repository. Download the original files from UCI and place them in:

```text
data/raw/
```

The dataset is distributed under the Creative Commons Attribution 4.0 International licence. Refer to the official UCI dataset page for attribution and usage details.

---

## Machine Learning Methodology

### Prediction Target

G3 — Final examination grade.

### Experiment 1: Early Prediction

Uses available student characteristics, study habits, family information, and other eligible predictors.

G1 and G2 are excluded.

### Experiment 2: Late Prediction

Uses the eligible early prediction features along with G1 and G2.

### Leakage Prevention

Features derived from G3 are excluded from model inputs.

Preprocessing is performed inside Scikit-learn pipelines so that imputers, encoders, and scalers are fitted on training data rather than the test data.

### Evaluation Metrics

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

The initial model-selection results are exploratory. A separate validation process should be used for a final unbiased performance estimate.

---

## Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate into the project

```bash
cd 01_Student_Performance_Analysis
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Download the dataset

Download the UCI Student Performance dataset and place:

```text
student-mat.csv
student-por.csv
```

inside:

```text
data/raw/
```

### 7. Run the dashboard

```bash
python -m streamlit run dashboard/app.py
```

Open:

```text
http://localhost:8501
```

Note: The dashboard also requires the processed datasets, Stage 7 reports, and saved model artifacts. These are generated by the corresponding project processing and modelling scripts or obtained from the repository where included.

---

## Testing

Run the automated test suite:

```bash
python -m pytest tests -v
```

The initial Stage 9 validation run completed with:

```text
52 passed in 4.05s
```

This records the result of that test run, not a guarantee that every environment will produce identical results.

---

## Project Development Stages

| Stage | Description | Status |
|---|---|---|
| 0 | Environment Setup | Completed |
| 1 | Project Architecture | Completed |
| 2 | Dataset Collection | Completed |
| 3 | Exploratory Data Analysis | Completed |
| 4 | Data Cleaning and Preprocessing | Completed |
| 5 | Statistical Analysis | Completed |
| 6 | Advanced Visualization | Completed |
| 7 | Machine Learning | Completed |
| 8 | Interactive Dashboard | Completed |
| 9 | Testing and Validation | Completed |
| 10 | GitHub and Documentation | In Progress |

---

## Limitations

- The dataset represents students from two Portuguese schools.
- Results may not generalize to other institutions or populations.
- Observational associations do not establish causation.
- Grade predictions are estimates, not guaranteed outcomes.
- The project's 10/20 pass threshold is an analytical convention.

---

## Future Improvements

- Improve model evaluation using a final untouched test set.
- Add more robust model monitoring.
- Improve dashboard accessibility.
- Add additional predictive algorithms.
- Add model explainability using feature importance and SHAP.
- Deploy the dashboard after final validation.

---

## Author

Student Performance Analysis & Academic Insights

Developed as a Data Science and Machine Learning portfolio project.

---

## Acknowledgements

Cortez, P. (2008). Student Performance Dataset.

UCI Machine Learning Repository.

https://archive.ics.uci.edu/dataset/320/student+performance