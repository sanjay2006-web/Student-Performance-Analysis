
"""
PROJECT 01: Student Performance Analysis
STAGE 4: DATA CLEANING AND PREPROCESSING

Batch 4.1 - Data validation
Batch 4.2 - Missing-value treatment
Batch 4.3 - Duplicate investigation
Batch 4.4 - Outlier analysis
Batch 4.5 - Categorical encoding
Batch 4.6 - Feature engineering
Batch 4.7 - Save cleaned datasets
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

RAW_DIR = PROJECT_ROOT / "data" / "raw"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

REPORT_DIR = PROJECT_ROOT / "reports" / "exports"


PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


MATH_FILE = RAW_DIR / "student-mat.csv"

PORTUGUESE_FILE = RAW_DIR / "student-por.csv"


EXPECTED_COLUMNS = 33

GRADE_COLUMNS = ["G1", "G2", "G3"]

NUMERIC_COLUMNS = [
    "age",
    "Medu",
    "Fedu",
    "traveltime",
    "studytime",
    "failures",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
    "G1",
    "G2",
    "G3"
]

CATEGORICAL_COLUMNS = [
    "school",
    "sex",
    "address",
    "famsize",
    "Pstatus",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic"
]


# ============================================================
# BATCH 4.1 - DATA VALIDATION
# ============================================================

def validate_datasets(math_df, portuguese_df):

    print("\n" + "=" * 65)
    print("BATCH 4.1 - DATA VALIDATION")
    print("=" * 65)

    datasets = {
        "Mathematics": math_df,
        "Portuguese": portuguese_df
    }

    results = []

    for subject, df in datasets.items():

        print(f"\nValidating {subject} dataset")

        checks = {

            "expected_columns":
                len(df.columns) == EXPECTED_COLUMNS,

            "unique_column_names":
                not df.columns.duplicated().any(),

            "required_grade_columns":
                all(col in df.columns for col in GRADE_COLUMNS),

            "required_numeric_columns":
                all(col in df.columns for col in NUMERIC_COLUMNS),

            "required_categorical_columns":
                all(col in df.columns for col in CATEGORICAL_COLUMNS),

            "valid_grade_range":
                df[GRADE_COLUMNS].apply(
                    lambda col: col.between(0, 20).all()
                ).all(),

            "valid_age_range":
                df["age"].between(15, 22).all(),

            "valid_studytime_range":
                df["studytime"].between(1, 4).all(),

            "valid_absences":
                (df["absences"] >= 0).all()

        }

        for check, passed in checks.items():

            print(
                f"{check}: "
                f"{'PASS' if passed else 'FAIL'}"
            )

            results.append({

                "subject": subject,

                "validation": check,

                "status": "PASS" if passed else "FAIL"

            })

        if not all(checks.values()):

            raise ValueError(
                f"Validation failed for {subject}. "
                "Inspect the dataset before continuing."
            )

    report = pd.DataFrame(results)

    report.to_csv(
        REPORT_DIR / "validation_report.csv",
        index=False
    )

    print("\nValidation completed successfully.")

    return report


# ============================================================
# BATCH 4.2 - MISSING VALUE TREATMENT
# ============================================================

def handle_missing_values(math_df, portuguese_df):

    print("\n" + "=" * 65)
    print("BATCH 4.2 - MISSING VALUE TREATMENT")
    print("=" * 65)

    datasets = {

        "Mathematics": math_df.copy(),

        "Portuguese": portuguese_df.copy()

    }

    cleaned = {}

    missing_results = []

    for subject, df in datasets.items():

        print(f"\nProcessing {subject}")

        for column in df.columns:

            missing_count = int(
                df[column].isnull().sum()
            )

            missing_results.append({

                "subject": subject,

                "column": column,

                "missing_before": missing_count

            })

            if missing_count == 0:
                continue

            if column in NUMERIC_COLUMNS:

                replacement = df[column].median()

                df[column] = df[column].fillna(
                    replacement
                )

            else:

                mode = df[column].mode()

                if not mode.empty:

                    df[column] = df[column].fillna(
                        mode.iloc[0]
                    )

        remaining = int(df.isnull().sum().sum())

        print("Remaining missing values:", remaining)

        if remaining > 0:

            raise ValueError(
                f"Missing values remain in {subject}"
            )

        cleaned[subject] = df

    report = pd.DataFrame(missing_results)

    report.to_csv(
        REPORT_DIR / "missing_values_report.csv",
        index=False
    )

    return cleaned["Mathematics"], cleaned["Portuguese"]


# ============================================================
# BATCH 4.3 - DUPLICATE INVESTIGATION
# ============================================================

def investigate_duplicates(math_df, portuguese_df):

    print("\n" + "=" * 65)
    print("BATCH 4.3 - DUPLICATE INVESTIGATION")
    print("=" * 65)

    datasets = {

        "Mathematics": math_df.copy(),

        "Portuguese": portuguese_df.copy()

    }

    cleaned = {}

    duplicate_results = []

    for subject, df in datasets.items():

        before = len(df)

        duplicate_count = int(
            df.duplicated().sum()
        )

        print(f"\n{subject}")

        print("Original records:", before)

        print("Duplicate records:", duplicate_count)

        df = df.drop_duplicates().reset_index(drop=True)

        after = len(df)

        duplicate_results.append({

            "subject": subject,

            "original_records": before,

            "duplicate_records": duplicate_count,

            "removed_records": before - after,

            "remaining_records": after

        })

        cleaned[subject] = df

    report = pd.DataFrame(duplicate_results)

    report.to_csv(
        REPORT_DIR / "duplicate_report.csv",
        index=False
    )

    return cleaned["Mathematics"], cleaned["Portuguese"]


# ============================================================
# BATCH 4.4 - OUTLIER ANALYSIS
# ============================================================

def analyze_outliers(math_df, portuguese_df):

    print("\n" + "=" * 65)
    print("BATCH 4.4 - OUTLIER ANALYSIS")
    print("=" * 65)

    datasets = {

        "Mathematics": math_df,

        "Portuguese": portuguese_df

    }

    outlier_results = []

    for subject, df in datasets.items():

        print(f"\n{subject}")

        for column in NUMERIC_COLUMNS:

            q1 = df[column].quantile(0.25)

            q3 = df[column].quantile(0.75)

            iqr = q3 - q1

            lower = q1 - 1.5 * iqr

            upper = q3 + 1.5 * iqr

            outlier_count = int(

                (
                    (df[column] < lower) |
                    (df[column] > upper)
                ).sum()

            )

            outlier_results.append({

                "subject": subject,

                "column": column,

                "Q1": round(float(q1), 2),

                "Q3": round(float(q3), 2),

                "IQR": round(float(iqr), 2),

                "lower_bound": round(float(lower), 2),

                "upper_bound": round(float(upper), 2),

                "outlier_count": outlier_count

            })

            if outlier_count > 0:

                print(
                    f"{column}: "
                    f"{outlier_count} potential outliers"
                )

    report = pd.DataFrame(outlier_results)

    report.to_csv(
        REPORT_DIR / "outlier_report.csv",
        index=False
    )

    print("\nOutlier report generated.")

    print(
        "\nImportant: Potential outliers are flagged, "
        "not automatically deleted."
    )

    return report


# ============================================================
# BATCH 4.5 - CATEGORICAL ENCODING
# ============================================================

def encode_categorical_data(math_df, portuguese_df):

    print("\n" + "=" * 65)
    print("BATCH 4.5 - CATEGORICAL ENCODING")
    print("=" * 65)

    math = math_df.copy()

    portuguese = portuguese_df.copy()

    # Preserve the original cleaned datasets.
    # Encoding is performed on separate model-ready copies.

    math["subject"] = "Mathematics"

    portuguese["subject"] = "Portuguese"

    math["_dataset"] = "math"

    portuguese["_dataset"] = "portuguese"

    combined = pd.concat(
        [math, portuguese],
        ignore_index=True
    )

    # Exclude the internal dataset marker from model features.
    combined = pd.get_dummies(

        combined,

        columns=CATEGORICAL_COLUMNS,

        dtype=int

    )

    # Subject is metadata, not an automatic model feature.
    combined = combined.drop(columns=["subject"])

    math_encoded = combined[
        combined["_dataset"] == "math"
    ].drop(columns=["_dataset"]).reset_index(drop=True)

    portuguese_encoded = combined[
        combined["_dataset"] == "portuguese"
    ].drop(columns=["_dataset"]).reset_index(drop=True)

    combined_encoded = combined.drop(
        columns=["_dataset"]
    ).reset_index(drop=True)

    print("Categorical encoding completed.")

    print("Mathematics encoded shape:", math_encoded.shape)

    print("Portuguese encoded shape:", portuguese_encoded.shape)

    print("Combined encoded shape:", combined_encoded.shape)

    return math_encoded, portuguese_encoded, combined_encoded


# ============================================================
# BATCH 4.6 - FEATURE ENGINEERING
# ============================================================

def engineer_features(math_df, portuguese_df):

    print("\n" + "=" * 65)
    print("BATCH 4.6 - FEATURE ENGINEERING")
    print("=" * 65)

    datasets = {

        "Mathematics": math_df.copy(),

        "Portuguese": portuguese_df.copy()

    }

    feature_results = []

    engineered = {}

    for subject, df in datasets.items():

        print(f"\nEngineering features: {subject}")

        # 1. Average examination grade.

        df["average_grade"] = (

            df[["G1", "G2", "G3"]].mean(axis=1)

        )

        # 2. Grade improvement.

        df["grade_improvement"] = (
            df["G3"] - df["G1"]
        )

        # 3. Academic performance category.

        df["performance_category"] = pd.cut(

            df["G3"],

            bins=[-1, 9, 13, 16, 20],

            labels=[

                "Needs Improvement",

                "Average",

                "Good",

                "Excellent"

            ]

        ).astype(str)

        # 4. Study intensity.

        df["study_intensity"] = pd.cut(

            df["studytime"],

            bins=[0, 1, 2, 4],

            labels=[

                "Low",

                "Moderate",

                "High"

            ]

        ).astype(str)

        # 5. Attendance category.

        df["attendance_category"] = pd.cut(

            df["absences"],

            bins=[-1, 0, 5, 10, float("inf")],

            labels=[

                "No Absences",

                "Low Absences",

                "Moderate Absences",

                "High Absences"

            ]

        ).astype(str)

        # 6. Previous failure indicator.

        df["previous_failure_flag"] = (

            df["failures"] > 0

        ).astype(int)

        # 7. Grade progression category.

        df["grade_progression"] = np.select(

            [

                df["G3"] > df["G1"],

                df["G3"] < df["G1"]

            ],

            [

                "Improved",

                "Declined"

            ],

            default="Unchanged"

        )

        new_features = [

            "average_grade",

            "grade_improvement",

            "performance_category",

            "study_intensity",

            "attendance_category",

            "previous_failure_flag",

            "grade_progression"

        ]

        for feature in new_features:

            feature_results.append({

                "subject": subject,

                "feature": feature,

                "unique_values": int(
                    df[feature].nunique()
                )

            })

        engineered[subject] = df

        print("New features created:", len(new_features))

    report = pd.DataFrame(feature_results)

    report.to_csv(

        REPORT_DIR / "feature_engineering_report.csv",

        index=False

    )

    return engineered["Mathematics"], engineered["Portuguese"]


# ============================================================
# BATCH 4.7 - SAVE CLEANED DATASETS
# ============================================================

def save_processed_datasets(
    math_df,
    portuguese_df,
    math_encoded,
    portuguese_encoded,
    combined_encoded
):

    print("\n" + "=" * 65)
    print("BATCH 4.7 - SAVING PROCESSED DATASETS")
    print("=" * 65)

    outputs = {

        "cleaned_math.csv": math_df,

        "cleaned_portuguese.csv": portuguese_df,

        "model_ready_math.csv": math_encoded,

        "model_ready_portuguese.csv": portuguese_encoded,

        "student_performance_combined.csv": combined_encoded

    }

    for filename, df in outputs.items():

        destination = PROCESSED_DIR / filename

        df.to_csv(
            destination,
            index=False
        )

        print(
            f"Saved: {filename} | "
            f"Rows: {len(df)} | "
            f"Columns: {len(df.columns)}"
        )

    metadata = {

        "project": "Student Performance Analysis",

        "stage": "Stage 4",

        "processing": {

            "missing_values": "Treated where necessary",

            "duplicates": "Investigated and exact duplicates removed",

            "outliers": "Identified using IQR; retained",

            "categorical_encoding": "One-hot encoding",

            "feature_engineering": True

        },

        "datasets": {

            "mathematics_records": len(math_df),

            "portuguese_records": len(portuguese_df),

            "combined_records": len(combined_encoded)

        },

        "features_created": [

            "average_grade",

            "grade_improvement",

            "performance_category",

            "study_intensity",

            "attendance_category",

            "previous_failure_flag",

            "grade_progression"

        ]

    }

    with open(

        PROCESSED_DIR / "preprocessing_metadata.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\nAll processed datasets saved successfully.")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("\n")

    print("*" * 70)

    print("STUDENT PERFORMANCE ANALYSIS")

    print("STAGE 4 - DATA CLEANING AND PREPROCESSING")

    print("*" * 70)

    # Load original data.

    math_df = pd.read_csv(
        MATH_FILE,
        sep=";"
    )

    portuguese_df = pd.read_csv(
        PORTUGUESE_FILE,
        sep=";"
    )

    print("\nOriginal datasets loaded.")

    # Batch 4.1

    validate_datasets(
        math_df,
        portuguese_df
    )

    # Batch 4.2

    math_df, portuguese_df = handle_missing_values(
        math_df,
        portuguese_df
    )

    # Batch 4.3

    math_df, portuguese_df = investigate_duplicates(
        math_df,
        portuguese_df
    )

    # Batch 4.4

    analyze_outliers(
        math_df,
        portuguese_df
    )

    # Batch 4.5

    math_encoded, portuguese_encoded, combined_encoded = (
        encode_categorical_data(
            math_df,
            portuguese_df
        )
    )

    # Batch 4.6

    math_df, portuguese_df = engineer_features(
        math_df,
        portuguese_df
    )

    # Batch 4.7

    save_processed_datasets(

        math_df,

        portuguese_df,

        math_encoded,

        portuguese_encoded,

        combined_encoded

    )

    print("\n")

    print("*" * 70)

    print("STAGE 4 COMPLETED SUCCESSFULLY!")

    print("*" * 70)

    print("\nProcessed data:", PROCESSED_DIR)

    print("\nReports:", REPORT_DIR)


if __name__ == "__main__":

    main()
