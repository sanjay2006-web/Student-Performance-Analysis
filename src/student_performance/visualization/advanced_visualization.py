"""
PROJECT 01: STUDENT PERFORMANCE ANALYSIS

STAGE 6: ADVANCED DATA VISUALIZATION

Batch 6.1 - Academic performance
Batch 6.2 - Demographic analysis
Batch 6.3 - Study habits
Batch 6.4 - Attendance
Batch 6.5 - Family background
Batch 6.6 - Correlation analysis
Batch 6.7 - Professional visualization report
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
import plotly.express as px

warnings.filterwarnings("ignore")


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "data" / "processed"

FIGURE_ROOT = ROOT / "reports" / "figures" / "stage6"

EXPORT_DIR = ROOT / "reports" / "exports"

SUBJECTS = {
    "Mathematics": "cleaned_math.csv",
    "Portuguese": "cleaned_portuguese.csv"
}

PASS_MARK = 10

GRADE_COLUMNS = ["G1", "G2", "G3"]

sns.set_theme(
    style="whitegrid",
    context="notebook"
)


# ============================================================
# 2. DIRECTORY SETUP
# ============================================================

FOLDERS = {
    "academic": FIGURE_ROOT / "academic",
    "demographic": FIGURE_ROOT / "demographic",
    "study_habits": FIGURE_ROOT / "study_habits",
    "attendance": FIGURE_ROOT / "attendance",
    "family": FIGURE_ROOT / "family",
    "correlation": FIGURE_ROOT / "correlation"
}

for folder in FOLDERS.values():
    folder.mkdir(parents=True, exist_ok=True)

EXPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. LOAD DATASETS
# ============================================================

def load_data():

    datasets = {}

    for subject, filename in SUBJECTS.items():

        path = DATA_DIR / filename

        if not path.exists():

            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

        df = pd.read_csv(path)

        datasets[subject] = df

        print(
            f"{subject}: {df.shape}"
        )

    return datasets


# ============================================================
# HELPER: SAVE MATPLOTLIB CHART
# ============================================================

def save_chart(fig, folder, filename):

    path = folder / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {path}")


# ============================================================
# BATCH 6.1 - ACADEMIC PERFORMANCE VISUALIZATIONS
# ============================================================

def academic_visualizations(datasets):

    print("\nBATCH 6.1 - ACADEMIC PERFORMANCE")

    summary = []

    # 1. Grade distributions.

    fig, axes = plt.subplots(
        1, 2,
        figsize=(15, 6)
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
            label="Pass threshold"
        )

        ax.set_title(
            f"{subject} Final Grade Distribution"
        )

        ax.legend()

    save_chart(
        fig,
        FOLDERS["academic"],
        "grade_distribution.png"
    )

    # 2. Grade progression.

    progression = []

    for subject, df in datasets.items():

        for grade in GRADE_COLUMNS:

            progression.append({

                "subject": subject,

                "examination": grade,

                "average_grade": df[grade].mean()

            })

    progression_df = pd.DataFrame(progression)

    fig = plt.figure(figsize=(10, 6))

    sns.lineplot(
        data=progression_df,
        x="examination",
        y="average_grade",
        hue="subject",
        marker="o"
    )

    plt.title("Average Academic Grade Progression")

    plt.xlabel("Examination Period")

    plt.ylabel("Average Grade")

    save_chart(
        fig,
        FOLDERS["academic"],
        "grade_progression.png"
    )

    # 3. Pass/fail comparison.

    pass_data = []

    for subject, df in datasets.items():

        passed = int(
            (df["G3"] >= PASS_MARK).sum()
        )

        failed = int(
            (df["G3"] < PASS_MARK).sum()
        )

        pass_data.extend([

            {
                "subject": subject,
                "status": "Passed",
                "students": passed
            },

            {
                "subject": subject,
                "status": "Below threshold",
                "students": failed
            }

        ])

    pass_df = pd.DataFrame(pass_data)

    fig = plt.figure(figsize=(9, 6))

    sns.barplot(
        data=pass_df,
        x="subject",
        y="students",
        hue="status"
    )

    plt.title("Academic Performance Classification")

    save_chart(
        fig,
        FOLDERS["academic"],
        "pass_fail_comparison.png"
    )

    # 4. Interactive grade comparison.

    interactive = px.box(
        pd.concat(
            [
                df.assign(subject=subject)
                for subject, df in datasets.items()
            ],
            ignore_index=True
        ),
        x="subject",
        y="G3",
        color="subject",
        title="Interactive Final Grade Comparison"
    )

    interactive.write_html(
        FOLDERS["academic"] /
        "interactive_grade_comparison.html"
    )

    summary.append({
        "batch": "6.1",
        "charts": 4
    })

    return summary


# ============================================================
# BATCH 6.2 - DEMOGRAPHIC VISUALIZATIONS
# ============================================================

def demographic_visualizations(datasets):

    print("\nBATCH 6.2 - DEMOGRAPHIC ANALYSIS")

    combined = pd.concat(
        [
            df.assign(subject=subject)
            for subject, df in datasets.items()
        ],
        ignore_index=True
    )

    # 1. Age distribution.

    fig = plt.figure(figsize=(10, 6))

    sns.histplot(
        data=combined,
        x="age",
        hue="subject",
        multiple="dodge",
        bins=8
    )

    plt.title("Student Age Distribution")

    save_chart(
        fig,
        FOLDERS["demographic"],
        "age_distribution.png"
    )

    # 2. Sex distribution.

    sex_data = (
        combined.groupby(
            ["subject", "sex"]
        )
        .size()
        .reset_index(name="students")
    )

    fig = plt.figure(figsize=(9, 6))

    sns.barplot(
        data=sex_data,
        x="sex",
        y="students",
        hue="subject"
    )

    plt.title("Student Distribution by Sex")

    save_chart(
        fig,
        FOLDERS["demographic"],
        "sex_distribution.png"
    )

    # 3. Urban and rural performance.

    address_data = (
        combined.groupby(
            ["subject", "address"]
        )["G3"]
        .mean()
        .reset_index()
    )

    fig = plt.figure(figsize=(9, 6))

    sns.barplot(
        data=address_data,
        x="address",
        y="G3",
        hue="subject"
    )

    plt.title("Urban vs Rural Academic Performance")

    save_chart(
        fig,
        FOLDERS["demographic"],
        "urban_rural_performance.png"
    )

    # 4. Age and grade relationship.

    fig = plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=combined,
        x="age",
        y="G3",
        hue="subject"
    )

    plt.title("Age vs Academic Performance")

    save_chart(
        fig,
        FOLDERS["demographic"],
        "age_grade_relationship.png"
    )

    return [{
        "batch": "6.2",
        "charts": 4
    }]


# ============================================================
# BATCH 6.3 - STUDY HABITS VISUALIZATIONS
# ============================================================

def study_visualizations(datasets):

    print("\nBATCH 6.3 - STUDY HABITS")

    combined = pd.concat(
        [
            df.assign(subject=subject)
            for subject, df in datasets.items()
        ],
        ignore_index=True
    )

    # 1. Study time.

    study = (
        combined.groupby(
            ["subject", "studytime"]
        )["G3"]
        .mean()
        .reset_index()
    )

    fig = plt.figure(figsize=(10, 6))

    sns.lineplot(
        data=study,
        x="studytime",
        y="G3",
        hue="subject",
        marker="o"
    )

    plt.title("Study Time vs Final Grade")

    save_chart(
        fig,
        FOLDERS["study_habits"],
        "studytime_performance.png"
    )

    # 2. Previous failures.

    failures = (
        combined.groupby(
            ["subject", "failures"]
        )["G3"]
        .mean()
        .reset_index()
    )

    fig = plt.figure(figsize=(10, 6))

    sns.barplot(
        data=failures,
        x="failures",
        y="G3",
        hue="subject"
    )

    plt.title("Previous Failures vs Academic Performance")

    save_chart(
        fig,
        FOLDERS["study_habits"],
        "previous_failures.png"
    )

    # 3. Free time.

    fig = plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=combined,
        x="freetime",
        y="G3",
        hue="subject"
    )

    plt.title("Free Time vs Academic Performance")

    save_chart(
        fig,
        FOLDERS["study_habits"],
        "free_time_analysis.png"
    )

    # 4. Social activity.

    fig = plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=combined,
        x="goout",
        y="G3",
        hue="subject",
        alpha=0.6
    )

    plt.title("Social Activity vs Final Grade")

    save_chart(
        fig,
        FOLDERS["study_habits"],
        "social_activity.png"
    )

    return [{
        "batch": "6.3",
        "charts": 4
    }]


# ============================================================
# BATCH 6.4 - ATTENDANCE VISUALIZATIONS
# ============================================================

def attendance_visualizations(datasets):

    print("\nBATCH 6.4 - ATTENDANCE")

    combined = pd.concat(
        [
            df.assign(subject=subject)
            for subject, df in datasets.items()
        ],
        ignore_index=True
    )

    # 1. Absence distribution.

    fig = plt.figure(figsize=(10, 6))

    sns.histplot(
        data=combined,
        x="absences",
        hue="subject",
        bins=20
    )

    plt.title("Student Absence Distribution")

    save_chart(
        fig,
        FOLDERS["attendance"],
        "absence_distribution.png"
    )

    # 2. Absences and grades.

    fig = plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=combined,
        x="absences",
        y="G3",
        hue="subject",
        alpha=0.65
    )

    plt.title("Absences vs Final Grade")

    save_chart(
        fig,
        FOLDERS["attendance"],
        "absence_grade_relationship.png"
    )

    # 3. Absence categories.

    combined["absence_category"] = pd.cut(
        combined["absences"],
        bins=[-1, 0, 5, 10, 20, float("inf")],
        labels=[
            "0",
            "1-5",
            "6-10",
            "11-20",
            "Above 20"
        ]
    )

    absence_summary = (
        combined.groupby(
            ["subject", "absence_category"],
            observed=True
        )["G3"]
        .mean()
        .reset_index()
    )

    fig = plt.figure(figsize=(11, 6))

    sns.barplot(
        data=absence_summary,
        x="absence_category",
        y="G3",
        hue="subject"
    )

    plt.title("Absence Category vs Average Final Grade")

    save_chart(
        fig,
        FOLDERS["attendance"],
        "absence_category_performance.png"
    )

    return [{
        "batch": "6.4",
        "charts": 3
    }]


# ============================================================
# BATCH 6.5 - FAMILY BACKGROUND VISUALIZATIONS
# ============================================================

def family_visualizations(datasets):

    print("\nBATCH 6.5 - FAMILY BACKGROUND")

    combined = pd.concat(
        [
            df.assign(subject=subject)
            for subject, df in datasets.items()
        ],
        ignore_index=True
    )

    # 1. Family support.

    fig = plt.figure(figsize=(9, 6))

    sns.barplot(
        data=combined,
        x="famsup",
        y="G3",
        hue="subject",
        errorbar=None
    )

    plt.title("Family Educational Support vs Grades")

    save_chart(
        fig,
        FOLDERS["family"],
        "family_support.png"
    )

    # 2. School support.

    fig = plt.figure(figsize=(9, 6))

    sns.barplot(
        data=combined,
        x="schoolsup",
        y="G3",
        hue="subject",
        errorbar=None
    )

    plt.title("School Educational Support vs Grades")

    save_chart(
        fig,
        FOLDERS["family"],
        "school_support.png"
    )

    # 3. Parental education.

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 5)
    )

    sns.boxplot(
        data=combined,
        x="Medu",
        y="G3",
        hue="subject",
        ax=axes[0]
    )

    axes[0].set_title("Mother's Education vs Grades")

    sns.boxplot(
        data=combined,
        x="Fedu",
        y="G3",
        hue="subject",
        ax=axes[1]
    )

    axes[1].set_title("Father's Education vs Grades")

    save_chart(
        fig,
        FOLDERS["family"],
        "parental_education.png"
    )

    # 4. Family relationship quality.

    fig = plt.figure(figsize=(10, 6))

    sns.barplot(
        data=combined,
        x="famrel",
        y="G3",
        hue="subject",
        errorbar=None
    )

    plt.title("Family Relationship Quality vs Grades")

    save_chart(
        fig,
        FOLDERS["family"],
        "family_relationship.png"
    )

    return [{
        "batch": "6.5",
        "charts": 4
    }]


# ============================================================
# BATCH 6.6 - ADVANCED CORRELATION HEATMAPS
# ============================================================

def correlation_visualizations(datasets):

    print("\nBATCH 6.6 - CORRELATION ANALYSIS")

    for subject, df in datasets.items():

        numeric = df.select_dtypes(
            include=np.number
        )

        pearson = numeric.corr(
            method="pearson"
        )

        spearman = numeric.corr(
            method="spearman"
        )

        # Pearson heatmap.

        fig = plt.figure(figsize=(15, 12))

        sns.heatmap(
            pearson,
            cmap="coolwarm",
            center=0,
            annot=True,
            fmt=".2f",
            square=True
        )

        plt.title(
            f"{subject}: Pearson Correlation"
        )

        save_chart(
            fig,
            FOLDERS["correlation"],
            f"{subject.lower()}_pearson.png"
        )

        # Spearman heatmap.

        fig = plt.figure(figsize=(15, 12))

        sns.heatmap(
            spearman,
            cmap="vlag",
            center=0,
            annot=True,
            fmt=".2f",
            square=True
        )

        plt.title(
            f"{subject}: Spearman Correlation"
        )

        save_chart(
            fig,
            FOLDERS["correlation"],
            f"{subject.lower()}_spearman.png"
        )

        # G3-specific correlation ranking.

        grade_corr = (
            pearson["G3"]
            .drop("G3")
            .sort_values()
            .reset_index()
        )

        grade_corr.columns = [
            "feature",
            "correlation"
        ]

        fig = plt.figure(figsize=(11, 8))

        sns.barplot(
            data=grade_corr,
            x="correlation",
            y="feature"
        )

        plt.title(
            f"{subject}: Features Correlated with G3"
        )

        save_chart(
            fig,
            FOLDERS["correlation"],
            f"{subject.lower()}_grade_correlation.png"
        )

    return [{
        "batch": "6.6",
        "charts": 6
    }]


# ============================================================
# BATCH 6.7 - PROFESSIONAL VISUALIZATION REPORT
# ============================================================

def generate_visualization_report(batch_results):

    print("\nBATCH 6.7 - PROFESSIONAL REPORT")

    all_images = []

    for folder_name, folder in FOLDERS.items():

        for file in folder.iterdir():

            if file.is_file():

                all_images.append({

                    "category": folder_name,

                    "filename": file.name,

                    "path": str(
                        file.relative_to(ROOT)
                    ),

                    "format": file.suffix

                })

    report = {

        "project": "Student Performance Analysis",

        "stage": "Stage 6 - Advanced Data Visualization",

        "batches_completed": batch_results,

        "total_visualization_files": len(all_images),

        "visualizations": all_images,

        "methodology": [

            "Academic performance analysis",

            "Demographic analysis",

            "Study habits analysis",

            "Attendance analysis",

            "Family background analysis",

            "Pearson and Spearman correlation"

        ],

        "limitations": [

            "Visual associations do not establish causation.",

            "The dataset represents two Portuguese schools.",

            "Mathematics and Portuguese datasets may contain "
            "overlapping students."

        ]

    }

    output = EXPORT_DIR / "visualization_report.json"

    with open(
        output,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nVisualization report saved.")

    print("Total visualization files:", len(all_images))

    return report


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 70)

    print("STUDENT PERFORMANCE ANALYSIS")

    print("STAGE 6 - ADVANCED DATA VISUALIZATION")

    print("=" * 70)

    datasets = load_data()

    results = []

    results.extend(
        academic_visualizations(datasets)
    )

    results.extend(
        demographic_visualizations(datasets)
    )

    results.extend(
        study_visualizations(datasets)
    )

    results.extend(
        attendance_visualizations(datasets)
    )

    results.extend(
        family_visualizations(datasets)
    )

    results.extend(
        correlation_visualizations(datasets)
    )

    report = generate_visualization_report(
        results
    )

    print("\n" + "=" * 70)

    print("STAGE 6 COMPLETED SUCCESSFULLY!")

    print("=" * 70)

    print(
        "Total visualization files:",
        report["total_visualization_files"]
    )

    print("Output directory:", FIGURE_ROOT)


if __name__ == "__main__":

    main()
