# Machine Learning Model Card

## Project

Student Performance Analysis & Academic Insights

## Prediction Objective

Estimate student final examination grades using student characteristics, study habits, and previous examination results.

## Target

G3 — Final examination grade.

## Models

1. Linear Regression
2. Random Forest Regressor
3. Gradient Boosting Regressor

## Prediction Experiments

### Early Prediction

Uses eligible student characteristics without G1 and G2.

### Late Prediction

Uses eligible student characteristics with G1 and G2.

## Evaluation Metrics

- MAE
- RMSE
- R² Score

The actual model results are stored in:

```text
reports/exports/stage7/model_comparison.csv
```

## Preprocessing

Numeric and categorical features are processed using Scikit-learn pipelines.

Numeric values are imputed and scaled.

Categorical values are imputed and one-hot encoded.

## Leakage Prevention

The final grade G3 is excluded from the input features.

Features derived directly from G3 are excluded.

Preprocessing operations are fitted within the training pipeline.

## Intended Use

Educational analysis and demonstration of machine learning techniques.

## Not Intended For

- Official academic grading.
- Student admission decisions.
- Scholarship eligibility decisions.
- High-stakes educational decisions.
- Automated evaluation of individual student ability.

## Limitations

The models are trained using historical observational data.

Their performance may vary across different schools, countries, age groups, and educational systems.

Predictions are estimates and should not be interpreted as guaranteed outcomes.

## Evaluation Status

Initial Stage 7 model comparison completed.

A more rigorous final evaluation should use model selection on training/validation data and an untouched test set.