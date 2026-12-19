"""
PROJECT 01: STUDENT PERFORMANCE ANALYSIS

STAGE 5: STATISTICAL ANALYSIS & ACADEMIC INSIGHTS

Batch 5.1 - Academic performance distribution
Batch 5.2 - Demographic analysis
Batch 5.3 - Study habits analysis
Batch 5.4 - Attendance analysis
Batch 5.5 - Family background analysis
Batch 5.6 - Correlation and statistical tests
Batch 5.7 - Professional analytical findings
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

from scipy.stats import (
    pearsonr,
    spearmanr,
    mannwhitneyu,
    kruskal,
    chi2_contingency
)

warnings.filterwarnings("ignore")

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "data" / "processed"

FIGURE_DIR = ROOT / "reports" / "figures"

EXPORT_DIR = ROOT / "reports" / "exports"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

PASS_MARK = 10

sns.set_theme(style="whitegrid")

GRADE_COLUMNS = ["G1", "G2", "G3"]


# ============================================================
# 2. LOAD DATASETS
# ============================================================

def load_data():

    print("\nLoading cleaned datasets...")

    math = pd.read_csv(
        DATA_DIR / "cleaned_math.csv"
    )

    portuguese = pd.read_csv(
        DATA_DIR / "cleaned_portuguese.csv"
    )

    print("Mathematics:", math.shape)

    print("Portuguese:", portuguese.shape)

    return math, portuguese


# ============================================================
# BATCH 5.1 - ACADEMIC PERFORMANCE DISTRIBUTION
# ============================================================

def academic_performance(math, portuguese):

    print("\nBATCH 5.1 - ACADEMIC PERFORMANCE")

    datasets = {
        "Mathematics": math,
        "Portuguese": portuguese
    }

    results = []

    for subject, df in datasets.items():

        for grade in GRADE_COLUMNS:

            results.append({

                "subject": subject,

                "examination": grade,

                "mean": round(df[grade].mean(), 2),

                "median": round(df[grade].median(), 2),

                "minimum": int(df[grade].min()),

                "maximum": int(df[grade].max()),

                "standard_deviation": round(
                    df[grade].std(), 2
                )

            })

    report = pd.DataFrame(results)

    report.to_csv(
        EXPORT_DIR / "academic_performance_report.csv",
        index=False
    )

    # Final grade distribution.

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 5)
    )

    for ax, (subject, df) in zip(
        axes,
        datasets.items()
    ):

        sns.histplot(
            data=df,
            x="G3",
            bins=15,
            kde=True,
            ax=ax
        )

        ax.axvline(
            PASS_MARK,
            linestyle="--",
            label="Pass threshold (10)"
        )

        ax.set_title(
            f"{subject} Final Grade Distribution"
        )

        ax.set_xlabel("Final Grade")

        ax.legend()

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "academic_performance.png",
        dpi=300
    )

    plt.close()

    # Pass/fail distribution.

    pass_results = []

    for subject, df in datasets.items():

        passed = int(
            (df["G3"] >= PASS_MARK).sum()
        )

        failed = int(
            (df["G3"] < PASS_MARK).sum()
        )

        pass_results.append({

            "subject": subject,

            "passed": passed,

            "failed": failed,

            "pass_percentage": round(
                passed / len(df) * 100, 2
            )

        })

    pass_df = pd.DataFrame(pass_results)

    pass_df.to_csv(
        EXPORT_DIR / "pass_fail_report.csv",
        index=False
    )

    print("\nAcademic performance:")

    print(report.to_string(index=False))

    print("\nPass/fail analysis:")

    print(pass_df.to_string(index=False))

    return report, pass_df


# ============================================================
# BATCH 5.2 - STUDENT DEMOGRAPHIC ANALYSIS
# ============================================================

def demographic_analysis(math, portuguese):

    print("\nBATCH 5.2 - DEMOGRAPHIC ANALYSIS")

    datasets = {
        "Mathematics": math,
        "Portuguese": portuguese
    }

    results = []

    features = [
        "age",
        "sex",
        "address",
        "school",
        "famsize",
        "Pstatus",
        "Medu",
        "Fedu"
    ]

    for subject, df in datasets.items():

        for feature in features:

            grouped = (
                df.groupby(
                    feature,
                    observed=True
                )["G3"]
                .agg(
                    students="count",
                    average_grade="mean",
                    median_grade="median"
                )
                .reset_index()
            )

            for _, row in grouped.iterrows():

                results.append({

                    "subject": subject,

                    "feature": feature,

                    "category": str(row[feature]),

                    "students": int(row["students"]),

                    "average_grade": round(
                        row["average_grade"], 2
                    ),

                    "median_grade": round(
                        row["median_grade"], 2
                    )

                })

    report = pd.DataFrame(results)

    report.to_csv(
        EXPORT_DIR / "demographic_report.csv",
        index=False
    )

    # Age visualization.

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    for ax, (subject, df) in zip(
        axes,
        datasets.items()
    ):

        sns.boxplot(
            data=df,
            x="age",
            y="G3",
            ax=ax
        )

        ax.set_title(
            f"{subject}: Age vs Final Grade"
        )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "demographic_analysis.png",
        dpi=300
    )

    plt.close()

    print("\nDemographic report generated.")

    return report


# ============================================================
# BATCH 5.3 - STUDY HABITS ANALYSIS
# ============================================================

def study_habits_analysis(math, portuguese):

    print("\nBATCH 5.3 - STUDY HABITS ANALYSIS")

    datasets = {
        "Mathematics": math,
        "Portuguese": portuguese
    }

    results = []

    features = [
        "studytime",
        "failures",
        "freetime",
        "goout",
        "Dalc",
        "Walc"
    ]

    for subject, df in datasets.items():

        for feature in features:

            grouped = (
                df.groupby(feature)["G3"]
                .agg(
                    students="count",
                    average_grade="mean"
                )
                .reset_index()
            )

            for _, row in grouped.iterrows():

                results.append({

                    "subject": subject,

                    "feature": feature,

                    "category": str(row[feature]),

                    "students": int(row["students"]),

                    "average_grade": round(
                        row["average_grade"], 2
                    )

                })

    report = pd.DataFrame(results)

    report.to_csv(
        EXPORT_DIR / "study_habits_report.csv",
        index=False
    )

    # Study time visualization.

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    for ax, (subject, df) in zip(
        axes,
        datasets.items()
    ):

        sns.barplot(
            data=df,
            x="studytime",
            y="G3",
            errorbar=None,
            ax=ax
        )

        ax.set_title(
            f"{subject}: Study Time vs Final Grade"
        )

        ax.set_xlabel(
            "Weekly Study Time Category"
        )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "study_habits.png",
        dpi=300
    )

    plt.close()

    print("\nStudy habits report generated.")

    return report


# ============================================================
# BATCH 5.4 - ATTENDANCE ANALYSIS
# ============================================================

def attendance_analysis(math, portuguese):

    print("\nBATCH 5.4 - ATTENDANCE ANALYSIS")

    datasets = {
        "Mathematics": math,
        "Portuguese": portuguese
    }

    results = []

    for subject, df in datasets.items():

        temp = df.copy()

        temp["absence_category"] = pd.cut(

            temp["absences"],

            bins=[
                -1, 0, 5, 10, 20, float("inf")
            ],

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
                "absence_category",
                observed=True
            )["G3"]
            .agg(
                students="count",
                average_grade="mean",
                median_grade="median"
            )
            .reset_index()
        )

        for _, row in grouped.iterrows():

            results.append({

                "subject": subject,

                "absence_category": str(
                    row["absence_category"]
                ),

                "students": int(row["students"]),

                "average_grade": round(
                    row["average_grade"], 2
                ),

                "median_grade": round(
                    row["median_grade"], 2
                )

            })

    report = pd.DataFrame(results)

    report.to_csv(
        EXPORT_DIR / "attendance_report.csv",
        index=False
    )

    # Visualization.

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=report,
        x="absence_category",
        y="average_grade",
        hue="subject"
    )

    plt.title(
        "Student Absences vs Average Final Grade"
    )

    plt.xlabel("Absence Category")

    plt.ylabel("Average Final Grade")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "attendance_analysis.png",
        dpi=300
    )

    plt.close()

    print("\nAttendance report generated.")

    return report


# ============================================================
# BATCH 5.5 - FAMILY BACKGROUND ANALYSIS
# ============================================================

def family_background_analysis(math, portuguese):

    print("\nBATCH 5.5 - FAMILY BACKGROUND ANALYSIS")

    datasets = {
        "Mathematics": math,
        "Portuguese": portuguese
    }

    features = [
        "famsup",
        "schoolsup",
        "Medu",
        "Fedu",
        "Mjob",
        "Fjob",
        "guardian",
        "famrel"
    ]

    results = []

    for subject, df in datasets.items():

        for feature in features:

            grouped = (
                df.groupby(
                    feature,
                    observed=True
                )["G3"]
                .agg(
                    students="count",
                    average_grade="mean"
                )
                .reset_index()
            )

            for _, row in grouped.iterrows():

                results.append({

                    "subject": subject,

                    "feature": feature,

                    "category": str(row[feature]),

                    "students": int(row["students"]),

                    "average_grade": round(
                        row["average_grade"], 2
                    )

                })

    report = pd.DataFrame(results)

    report.to_csv(
        EXPORT_DIR / "family_background_report.csv",
        index=False
    )

    # Family support visualization.

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    for ax, (subject, df) in zip(
        axes,
        datasets.items()
    ):

        sns.barplot(
            data=df,
            x="famsup",
            y="G3",
            errorbar=None,
            ax=ax
        )

        ax.set_title(
            f"{subject}: Family Support vs Grades"
        )

        ax.set_xlabel("Family Educational Support")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "family_background.png",
        dpi=300
    )

    plt.close()

    print("\nFamily background report generated.")

    return report


# ============================================================
# BATCH 5.6 - CORRELATION AND STATISTICAL TESTS
# ============================================================

def statistical_analysis(math, portuguese):

    print("\nBATCH 5.6 - STATISTICAL ANALYSIS")

    datasets = {
        "Mathematics": math,
        "Portuguese": portuguese
    }

    correlation_results = []

    test_results = []

    for subject, df in datasets.items():

        # ----------------------------------------------
        # PEARSON AND SPEARMAN CORRELATION
        # ----------------------------------------------

        features = [
            "studytime",
            "absences",
            "failures",
            "age",
            "famrel",
            "goout",
            "health"
        ]

        for feature in features:

            pearson_value, pearson_p = pearsonr(
                df[feature],
                df["G3"]
            )

            spearman_value, spearman_p = spearmanr(
                df[feature],
                df["G3"]
            )

            correlation_results.append({

                "subject": subject,

                "feature": feature,

                "pearson_correlation": round(
                    pearson_value, 4
                ),

                "pearson_p_value": round(
                    pearson_p, 6
                ),

                "spearman_correlation": round(
                    spearman_value, 4
                ),

                "spearman_p_value": round(
                    spearman_p, 6
                )

            })

        # ----------------------------------------------
        # MANN-WHITNEY: FAMILY SUPPORT
        # ----------------------------------------------

        yes = df.loc[
            df["famsup"] == "yes", "G3"
        ]

        no = df.loc[
            df["famsup"] == "no", "G3"
        ]

        if len(yes) > 0 and len(no) > 0:

            statistic, p_value = mannwhitneyu(
                yes,
                no,
                alternative="two-sided"
            )

            test_results.append({

                "subject": subject,

                "test": "Mann-Whitney U",

                "comparison": "Family support: yes vs no",

                "statistic": float(statistic),

                "p_value": float(p_value)

            })

        # ----------------------------------------------
        # KRUSKAL-WALLIS: STUDY TIME
        # ----------------------------------------------

        groups = [

            group["G3"].to_numpy()

            for _, group in df.groupby("studytime")

            if len(group) > 0

        ]

        if len(groups) >= 2:

            statistic, p_value = kruskal(*groups)

            test_results.append({

                "subject": subject,

                "test": "Kruskal-Wallis",

                "comparison": "Study time categories",

                "statistic": float(statistic),

                "p_value": float(p_value)

            })

        # ----------------------------------------------
        # CHI-SQUARE: FAMILY SUPPORT AND PASS STATUS
        # ----------------------------------------------

        contingency = pd.crosstab(

            df["famsup"],

            df["G3"] >= PASS_MARK

        )

        statistic, p_value, _, _ = chi2_contingency(
            contingency
        )

        test_results.append({

            "subject": subject,

            "test": "Chi-square",

            "comparison": "Family support vs pass status",

            "statistic": float(statistic),

            "p_value": float(p_value)

        })

    correlation_df = pd.DataFrame(
        correlation_results
    )

    tests_df = pd.DataFrame(
        test_results
    )

    correlation_df.to_csv(
        EXPORT_DIR / "correlation_report.csv",
        index=False
    )

    tests_df.to_csv(
        EXPORT_DIR / "statistical_tests.csv",
        index=False
    )

    # Mathematics correlation heatmap.

    plt.figure(figsize=(13, 10))

    numeric = math.select_dtypes(
        include=np.number
    )

    correlation = numeric.corr()

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0
    )

    plt.title(
        "Mathematics Dataset Correlation Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "correlation_analysis.png",
        dpi=300
    )

    plt.close()

    print("\nCorrelation results:")

    print(
        correlation_df.to_string(index=False)
    )

    print("\nStatistical tests:")

    print(
        tests_df.to_string(index=False)
    )

    return correlation_df, tests_df


# ============================================================
# BATCH 5.7 - PROFESSIONAL ANALYTICAL FINDINGS
# ============================================================

def generate_professional_insights(
    math,
    portuguese,
    pass_report,
    correlation_df,
    tests_df
):

    print("\nBATCH 5.7 - PROFESSIONAL INSIGHTS")

    datasets = {
        "Mathematics": math,
        "Portuguese": portuguese
    }

    insights = {

        "project": "Student Performance Analysis",

        "stage": "Stage 5",

        "methodology": "Exploratory statistical analysis",

        "pass_threshold": PASS_MARK,

        "subjects": {}

    }

    for subject, df in datasets.items():

        average = float(df["G3"].mean())

        median = float(df["G3"].median())

        std = float(df["G3"].std())

        pass_rate = float(

            pass_report.loc[
                pass_report["subject"] == subject,
                "pass_percentage"
            ].iloc[0]

        )

        study_average = (

            df.groupby("studytime")["G3"]
            .mean()
            .round(2)
            .to_dict()

        )

        absence_average = (

            df.groupby(
                pd.cut(
                    df["absences"],
                    bins=[-1, 0, 5, 10, 20, float("inf")],
                    labels=["0", "1-5", "6-10", "11-20", "Above 20"]
                ),
                observed=True
            )["G3"]
            .mean()
            .round(2)
            .to_dict()

        )

        subject_correlations = correlation_df.loc[
            correlation_df["subject"] == subject
        ]

        strongest = subject_correlations.iloc[
            subject_correlations[
                "spearman_correlation"
            ].abs().argmax()
        ]

        insights["subjects"][subject] = {

            "student_records": len(df),

            "average_final_grade": round(
                average, 2
            ),

            "median_final_grade": round(
                median, 2
            ),

            "grade_standard_deviation": round(
                std, 2
            ),

            "pass_percentage": round(
                pass_rate, 2
            ),

            "study_time_average_grades": {

                str(k): float(v)

                for k, v in study_average.items()

            },

            "absence_average_grades": {

                str(k): float(v)

                for k, v in absence_average.items()

            },

            "strongest_examined_spearman_association": {

                "feature": strongest["feature"],

                "correlation": float(
                    strongest["spearman_correlation"]
                ),

                "p_value": float(
                    strongest["spearman_p_value"]
                )

            }

        }

    # Statistical significance labels are exploratory.
    insights["statistical_tests"] = []

    for _, row in tests_df.iterrows():

        insights["statistical_tests"].append({

            "subject": row["subject"],

            "test": row["test"],

            "comparison": row["comparison"],

            "p_value": float(row["p_value"]),

            "significant_at_0_05": bool(
                row["p_value"] < 0.05
            )

        })

    insights["limitations"] = [

        "Observational data cannot establish causation.",

        "The dataset represents two Portuguese schools.",

        "Statistical tests are exploratory.",

        "Multiple testing has not been adjusted.",

        "The dataset does not contain a universal student identifier."

    ]

    with open(
        EXPORT_DIR / "professional_insights.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            insights,
            file,
            indent=4
        )

    print("\nProfessional insights generated.")

    for subject, result in insights["subjects"].items():

        print(f"\n{subject}")

        print(
            "Average final grade:",
            result["average_final_grade"]
        )

        print(
            "Pass percentage:",
            result["pass_percentage"]
        )

        print(
            "Strongest examined association:",
            result["strongest_examined_spearman_association"]
        )

    return insights


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 70)

    print("STUDENT PERFORMANCE ANALYSIS")

    print("STAGE 5 - STATISTICAL ANALYSIS & ACADEMIC INSIGHTS")

    print("=" * 70)

    math, portuguese = load_data()

    # Batch 5.1

    _, pass_report = academic_performance(
        math,
        portuguese
    )

    # Batch 5.2

    demographic_analysis(
        math,
        portuguese
    )

    # Batch 5.3

    study_habits_analysis(
        math,
        portuguese
    )

    # Batch 5.4

    attendance_analysis(
        math,
        portuguese
    )

    # Batch 5.5

    family_background_analysis(
        math,
        portuguese
    )

    # Batch 5.6

    correlation_df, tests_df = statistical_analysis(
        math,
        portuguese
    )

    # Batch 5.7

    generate_professional_insights(
        math,
        portuguese,
        pass_report,
        correlation_df,
        tests_df
    )

    print("\n" + "=" * 70)

    print("STAGE 5 COMPLETED SUCCESSFULLY!")

    print("=" * 70)

    print("\nReports:", EXPORT_DIR)

    print("\nFigures:", FIGURE_DIR)


if __name__ == "__main__":

    main()
