
r"""
PROJECT 01: Student Performance Analysis
STAGE 3: Exploratory Data Analysis

Batches:
3.1 - Load datasets
3.2 - Inspect datasets
3.3 - Data quality analysis
3.4 - Statistical summaries
3.5 - Mathematics vs Portuguese comparison
3.6 - Academic performance insights
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


warnings.filterwarnings("ignore")

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

RAW_DATA = PROJECT_ROOT / "data" / "raw"

REPORTS = PROJECT_ROOT / "reports"

FIGURES = REPORTS / "figures"

EXPORTS = REPORTS / "exports"

FIGURES.mkdir(parents=True, exist_ok=True)
EXPORTS.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CONFIGURATION
# ============================================================

MATH_FILE = RAW_DATA / "student-mat.csv"

PORTUGUESE_FILE = RAW_DATA / "student-por.csv"

EXPECTED_COLUMNS = 33

GRADE_COLUMNS = ["G1", "G2", "G3"]

sns.set_theme(style="whitegrid")


# ============================================================
# BATCH 3.1 - LOAD DATASETS
# ============================================================

def load_datasets():

    print("\n" + "=" * 60)
    print("BATCH 3.1 - LOADING DATASETS")
    print("=" * 60)

    if not MATH_FILE.exists():
        raise FileNotFoundError(
            f"Mathematics dataset not found: {MATH_FILE}"
        )

    if not PORTUGUESE_FILE.exists():
        raise FileNotFoundError(
            f"Portuguese dataset not found: {PORTUGUESE_FILE}"
        )

    math_df = pd.read_csv(
        MATH_FILE,
        sep=";"
    )

    portuguese_df = pd.read_csv(
        PORTUGUESE_FILE,
        sep=";"
    )

    print("\nMathematics dataset loaded successfully.")

    print("Portuguese dataset loaded successfully.")

    print("\nMathematics shape:", math_df.shape)

    print("Portuguese shape:", portuguese_df.shape)

    return math_df, portuguese_df


# ============================================================
# BATCH 3.2 - DATASET INSPECTION
# ============================================================

def inspect_datasets(math_df, portuguese_df):

    print("\n" + "=" * 60)
    print("BATCH 3.2 - DATASET INSPECTION")
    print("=" * 60)

    datasets = {
        "Mathematics": math_df,
        "Portuguese": portuguese_df
    }

    for name, df in datasets.items():

        print(f"\n\n{name.upper()} DATASET")

        print("\nFirst 5 records:")

        print(df.head())

        print("\nLast 5 records:")

        print(df.tail())

        print("\nDataset information:")

        df.info()

        print("\nDataset dimensions:")

        print("Rows:", df.shape[0])

        print("Columns:", df.shape[1])

        print("\nColumn names:")

        print(df.columns.tolist())

        print("\nData types:")

        print(df.dtypes)

        print("\nRandom sample:")

        print(df.sample(min(5, len(df)), random_state=42))

        if len(df.columns) != EXPECTED_COLUMNS:

            raise ValueError(
                f"{name} dataset expected "
                f"{EXPECTED_COLUMNS} columns, "
                f"found {len(df.columns)}."
            )

        if df.columns.duplicated().any():

            raise ValueError(
                f"{name} dataset contains duplicate column names."
            )

        for column in GRADE_COLUMNS:

            if column not in df.columns:

                raise ValueError(
                    f"Missing expected grade column: {column}"
                )


# ============================================================
# BATCH 3.3 - DATA QUALITY ANALYSIS
# ============================================================

def analyze_data_quality(math_df, portuguese_df):

    print("\n" + "=" * 60)
    print("BATCH 3.3 - DATA QUALITY ANALYSIS")
    print("=" * 60)

    datasets = {
        "Mathematics": math_df,
        "Portuguese": portuguese_df
    }

    quality_results = []

    for name, df in datasets.items():

        print(f"\n{name.upper()}")

        missing_values = df.isnull().sum()

        total_missing = int(missing_values.sum())

        duplicate_rows = int(df.duplicated().sum())

        print("\nMissing values:")

        print(missing_values[missing_values > 0])

        print("\nTotal missing values:", total_missing)

        print("Duplicate records:", duplicate_rows)

        print("Unique records:", len(df.drop_duplicates()))

        for column in df.columns:

            quality_results.append({

                "subject": name,

                "column": column,

                "missing_values": int(
                    df[column].isnull().sum()
                ),

                "missing_percentage": round(
                    df[column].isnull().mean() * 100,
                    2
                ),

                "unique_values": int(
                    df[column].nunique()
                ),

                "data_type": str(df[column].dtype)

            })

    quality_df = pd.DataFrame(quality_results)

    quality_df.to_csv(
        EXPORTS / "data_quality_report.csv",
        index=False
    )

    print("\nData quality report exported.")

    return quality_df


# ============================================================
# BATCH 3.4 - STATISTICAL ANALYSIS
# ============================================================

def statistical_analysis(math_df, portuguese_df):

    print("\n" + "=" * 60)
    print("BATCH 3.4 - STATISTICAL ANALYSIS")
    print("=" * 60)

    datasets = {
        "Mathematics": math_df,
        "Portuguese": portuguese_df
    }

    statistics = {}

    for name, df in datasets.items():

        print(f"\n{name.upper()} STATISTICS")

        description = df.describe(
            include="all"
        ).transpose()

        print(description)

        statistics[name] = description

        filename = (
            "descriptive_statistics_math.csv"
            if name == "Mathematics"
            else "descriptive_statistics_portuguese.csv"
        )

        description.to_csv(
            EXPORTS / filename
        )

        print("\nMean grades:")

        print(df[GRADE_COLUMNS].mean())

        print("\nMedian grades:")

        print(df[GRADE_COLUMNS].median())

        print("\nStandard deviation:")

        print(df[GRADE_COLUMNS].std())

    print("\nStatistical reports exported.")

    return statistics


# ============================================================
# BATCH 3.5 - SUBJECT COMPARISON
# ============================================================

def compare_subjects(math_df, portuguese_df):

    print("\n" + "=" * 60)
    print("BATCH 3.5 - SUBJECT COMPARISON")
    print("=" * 60)

    comparison = []

    datasets = {
        "Mathematics": math_df,
        "Portuguese": portuguese_df
    }

    for subject, df in datasets.items():

        comparison.append({

            "subject": subject,

            "students": len(df),

            "average_G1": round(
                df["G1"].mean(), 2
            ),

            "average_G2": round(
                df["G2"].mean(), 2
            ),

            "average_G3": round(
                df["G3"].mean(), 2
            ),

            "median_G3": round(
                df["G3"].median(), 2
            ),

            "std_G3": round(
                df["G3"].std(), 2
            ),

            "minimum_G3": int(
                df["G3"].min()
            ),

            "maximum_G3": int(
                df["G3"].max()
            )

        })

    comparison_df = pd.DataFrame(comparison)

    print("\nSubject comparison:")

    print(comparison_df.to_string(index=False))

    comparison_df.to_csv(
        EXPORTS / "subject_comparison.csv",
        index=False
    )

    return comparison_df


# ============================================================
# BATCH 3.6 - ACADEMIC PERFORMANCE INSIGHTS
# ============================================================

def academic_insights(math_df, portuguese_df):

    print("\n" + "=" * 60)
    print("BATCH 3.6 - ACADEMIC PERFORMANCE INSIGHTS")
    print("=" * 60)

    datasets = {
        "Mathematics": math_df,
        "Portuguese": portuguese_df
    }

    # --------------------------------------------------------
    # INSIGHT 1: GRADE DISTRIBUTION
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    for subject, df in datasets.items():

        sns.histplot(
            data=df,
            x="G3",
            bins=15,
            kde=True,
            label=subject,
            alpha=0.45
        )

    plt.title("Final Grade Distribution")

    plt.xlabel("Final Grade (G3)")

    plt.ylabel("Number of Students")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        FIGURES / "grade_distribution.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # INSIGHT 2: SUBJECT COMPARISON
    # --------------------------------------------------------

    comparison_data = []

    for subject, df in datasets.items():

        for grade in GRADE_COLUMNS:

            comparison_data.append({

                "Subject": subject,

                "Grade": grade,

                "Average": df[grade].mean()

            })

    comparison_plot_df = pd.DataFrame(
        comparison_data
    )

    plt.figure(figsize=(9, 6))

    sns.barplot(
        data=comparison_plot_df,
        x="Grade",
        y="Average",
        hue="Subject"
    )

    plt.title("Average Grade Comparison")

    plt.ylabel("Average Grade")

    plt.xlabel("Examination Period")

    plt.tight_layout()

    plt.savefig(
        FIGURES / "subject_comparison.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # INSIGHT 3: STUDY TIME VS PERFORMANCE
    # --------------------------------------------------------

    study_results = []

    for subject, df in datasets.items():

        grouped = (
            df.groupby("studytime")["G3"]
            .agg(["mean", "count"])
            .reset_index()
        )

        grouped["subject"] = subject

        study_results.append(grouped)

    study_df = pd.concat(
        study_results,
        ignore_index=True
    )

    study_df.to_csv(
        EXPORTS / "studytime_analysis.csv",
        index=False
    )

    plt.figure(figsize=(10, 6))

    sns.lineplot(
        data=study_df,
        x="studytime",
        y="mean",
        hue="subject",
        marker="o"
    )

    plt.title("Study Time vs Average Final Grade")

    plt.xlabel("Weekly Study Time Category")

    plt.ylabel("Average Final Grade")

    plt.xticks([1, 2, 3, 4])

    plt.tight_layout()

    plt.savefig(
        FIGURES / "studytime_performance.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # INSIGHT 4: ABSENCES VS PERFORMANCE
    # --------------------------------------------------------

    absence_results = []

    for subject, df in datasets.items():

        temp = df.copy()

        temp["absence_group"] = pd.cut(

            temp["absences"],

            bins=[-1, 0, 5, 10, 20, float("inf")],

            labels=[
                "0",
                "1-5",
                "6-10",
                "11-20",
                "Above 20"
            ]

        )

        grouped = (

            temp.groupby(
                "absence_group",
                observed=False
            )["G3"]

            .agg(["mean", "count"])

            .reset_index()

        )

        grouped["subject"] = subject

        absence_results.append(grouped)

    absence_df = pd.concat(
        absence_results,
        ignore_index=True
    )

    absence_df.to_csv(
        EXPORTS / "absences_analysis.csv",
        index=False
    )

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=absence_df,
        x="absence_group",
        y="mean",
        hue="subject"
    )

    plt.title("Absences vs Average Final Grade")

    plt.xlabel("Number of Absences")

    plt.ylabel("Average Final Grade")

    plt.tight_layout()

    plt.savefig(
        FIGURES / "absences_performance.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # INSIGHT 5: GRADE CORRELATION
    # --------------------------------------------------------

    for subject, df in datasets.items():

        numeric_df = df.select_dtypes(
            include=np.number
        )

        correlation = numeric_df.corr()

        if subject == "Mathematics":

            plt.figure(figsize=(13, 10))

            sns.heatmap(
                correlation,
                annot=True,
                fmt=".2f",
                cmap="coolwarm",
                center=0
            )

            plt.title(
                "Mathematics Dataset Correlation"
            )

            plt.tight_layout()

            plt.savefig(
                FIGURES / "grade_correlation.png",
                dpi=300
            )

            plt.close()

        print(
            f"\n{subject} correlation with G3:"
        )

        print(
            correlation["G3"].sort_values(
                ascending=False
            )
        )

    print("\nAll visualizations generated successfully.")


# ============================================================
# 7. GENERATE FINAL EDA SUMMARY
# ============================================================

def generate_summary(
    math_df,
    portuguese_df,
    comparison_df,
    quality_df
):

    summary = {

        "project": "Student Performance Analysis",

        "stage": "Stage 3 - Exploratory Data Analysis",

        "datasets": {

            "Mathematics": {

                "records": len(math_df),

                "columns": len(math_df.columns),

                "average_final_grade": round(
                    float(math_df["G3"].mean()), 2
                ),

                "missing_values": int(
                    math_df.isnull().sum().sum()
                ),

                "duplicate_records": int(
                    math_df.duplicated().sum()
                )

            },

            "Portuguese": {

                "records": len(portuguese_df),

                "columns": len(portuguese_df.columns),

                "average_final_grade": round(
                    float(portuguese_df["G3"].mean()), 2
                ),

                "missing_values": int(
                    portuguese_df.isnull().sum().sum()
                ),

                "duplicate_records": int(
                    portuguese_df.duplicated().sum()
                )

            }

        },

        "total_records": (
            len(math_df) + len(portuguese_df)
        ),

        "quality_report_rows": len(quality_df),

        "subject_comparison": comparison_df.to_dict(
            orient="records"
        )

    }

    with open(
        EXPORTS / "eda_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nEDA summary exported successfully.")


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():

    print("\n")

    print("*" * 65)

    print("STUDENT PERFORMANCE ANALYSIS")

    print("STAGE 3 - EXPLORATORY DATA ANALYSIS")

    print("*" * 65)

    # Batch 3.1

    math_df, portuguese_df = load_datasets()

    # Batch 3.2

    inspect_datasets(
        math_df,
        portuguese_df
    )

    # Batch 3.3

    quality_df = analyze_data_quality(
        math_df,
        portuguese_df
    )

    # Batch 3.4

    statistical_analysis(
        math_df,
        portuguese_df
    )

    # Batch 3.5

    comparison_df = compare_subjects(
        math_df,
        portuguese_df
    )

    # Batch 3.6

    academic_insights(
        math_df,
        portuguese_df
    )

    # Final summary

    generate_summary(
        math_df,
        portuguese_df,
        comparison_df,
        quality_df
    )

    print("\n" + "*" * 65)

    print("STAGE 3 COMPLETED SUCCESSFULLY!")

    print("*" * 65)

    print("\nReports location:")

    print(EXPORTS)

    print("\nVisualization location:")

    print(FIGURES)


if __name__ == "__main__":

    main()
