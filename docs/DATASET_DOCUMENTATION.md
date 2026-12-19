# Dataset Documentation

## Dataset Name

Student Performance Dataset

## Source

UCI Machine Learning Repository

https://archive.ics.uci.edu/dataset/320/student+performance

## Original Research

Cortez, P. (2008). Using Data Mining to Predict Secondary School Student Performance.

## Dataset Description

The dataset contains student achievement and demographic information collected from two Portuguese schools.

Two subject datasets are used:

- Mathematics
- Portuguese language

## Original Files

| File | Subject |
|---|---|
| student-mat.csv | Mathematics |
| student-por.csv | Portuguese |

## Target Variable

G3 represents the final examination grade.

The original dataset uses a grade scale from 0 to 20.

## Important Variables

| Variable | Description |
|---|---|
| school | School identifier |
| sex | Student sex category |
| age | Student age |
| address | Urban or rural address category |
| studytime | Weekly study-time category |
| failures | Previous class failures |
| absences | Number of school absences |
| G1 | First-period grade |
| G2 | Second-period grade |
| G3 | Final grade |

## Data Processing

The project performs:

- Dataset validation.
- Missing-value analysis.
- Duplicate detection.
- Outlier analysis.
- Categorical encoding.
- Feature engineering.

Original raw data is preserved separately from processed data.

## Licence

The UCI dataset is distributed under Creative Commons Attribution 4.0 International.

Refer to the official UCI page for the exact licence and attribution requirements.

## Limitations

- The observations come from two Portuguese schools.
- The dataset is historical and may not reflect current educational environments.
- Some students may appear in both subject datasets.
- There is no universal student identifier for reliably linking all records.
- Correlations should not be interpreted as causal relationships.