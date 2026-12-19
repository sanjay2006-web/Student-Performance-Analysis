from pathlib import Path
import json
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np
import joblib

from components.charts import (
    grade_distribution,
    studytime_analysis,
    absence_analysis,
    correlation_heatmap,
    actual_vs_predicted
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

MODEL_DIR = (
    ROOT / "src" / "student_performance" /
    "models" / "saved_models"
)

REPORT_DIR = (
    ROOT / "reports" / "exports" / "stage7"
)

HISTORY_DIR = (
    ROOT / "dashboard" / "prediction_history"
)

HISTORY_DIR.mkdir(parents=True, exist_ok=True)

SUBJECT_FILES = {
    "Mathematics": DATA_DIR / "cleaned_math.csv",
    "Portuguese": DATA_DIR / "cleaned_portuguese.csv"
}

SUBJECT_KEYS = {
    "Mathematics": "math",
    "Portuguese": "portuguese"
}


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Student Performance Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 3. CUSTOM DESIGN
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #10131f;
        color: #ffffff;
    }

    [data-testid="stSidebar"] {
        background-color: #191e30;
    }

    .main-title {
        font-size: 34px;
        font-weight: 800;
        color: #a78bfa;
    }

    .sub-title {
        color: #b8bfd6;
        font-size: 15px;
    }

    div[data-testid="stMetric"] {
        background-color: #1d2438;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #303a57;
    }

    div[data-testid="stMetricValue"] {
        color: #a78bfa;
    }

    .section-title {
        color: #a78bfa;
        font-size: 23px;
        font-weight: 700;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 4. LOAD DATASETS
# ============================================================

@st.cache_data
def load_data(path):

    df = pd.read_csv(path)

    if "G3" not in df.columns:
        raise ValueError("Dataset is missing G3.")

    df["G3"] = pd.to_numeric(
        df["G3"],
        errors="coerce"
    )

    return df.dropna(subset=["G3"])


@st.cache_data
def load_model_comparison():

    path = REPORT_DIR / "model_comparison.csv"

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


@st.cache_data
def load_best_models():

    path = REPORT_DIR / "best_models_summary.json"

    if not path.exists():
        return []

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_feature_config(subject, experiment):

    path = REPORT_DIR / (
        f"{subject}_{experiment}_features.json"
    )

    if not path.exists():
        return {}

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def load_prediction_model(filename):

    path = MODEL_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Model not found: {filename}"
        )

    return joblib.load(path)


# ============================================================
# 5. LOAD PREDICTION HISTORY
# ============================================================

def save_prediction_history(record):

    history_file = HISTORY_DIR / "predictions.csv"

    new_record = pd.DataFrame([record])

    if history_file.exists():

        old_history = pd.read_csv(history_file)

        history = pd.concat(
            [old_history, new_record],
            ignore_index=True
        )

    else:
        history = new_record

    history.to_csv(
        history_file,
        index=False
    )


def load_prediction_history():

    history_file = HISTORY_DIR / "predictions.csv"

    if not history_file.exists():
        return pd.DataFrame()

    return pd.read_csv(history_file)


# ============================================================
# 6. SIDEBAR
# ============================================================

st.sidebar.markdown(
    "# 🎓 Student Intelligence"
)

st.sidebar.caption(
    "Academic Analytics & Machine Learning"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Academic Analytics",
        "Student Insights",
        "ML Model Comparison",
        "Performance Prediction",
        "Prediction History",
        "Project Information"
    ]
)

subject = st.sidebar.selectbox(
    "Select Subject",
    ["Mathematics", "Portuguese"]
)

st.sidebar.divider()

st.sidebar.caption(
    "Student Performance Analysis Project"
)

st.sidebar.caption(
    "Built using Python, Streamlit and Scikit-learn"
)


# ============================================================
# 7. LOAD SELECTED DATA
# ============================================================

try:

    df = load_data(
        SUBJECT_FILES[subject]
    )

except Exception as error:

    st.error(f"Dataset loading error: {error}")
    st.stop()


# ============================================================
# 8. DASHBOARD HEADER
# ============================================================

st.markdown(
    '<div class="main-title">'
    'Student Performance Intelligence'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Interactive academic analytics, student insights '
    'and machine learning predictions'
    '</div>',
    unsafe_allow_html=True
)

st.write("")


# ============================================================
# 9. DASHBOARD OVERVIEW
# ============================================================

if page == "Dashboard Overview":

    st.markdown(
        '<div class="section-title">'
        'Academic Performance Overview'
        '</div>',
        unsafe_allow_html=True
    )

    total_students = len(df)

    average_grade = df["G3"].mean()

    highest_grade = df["G3"].max()

    pass_rate = (
        (df["G3"] >= 10).mean() * 100
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f"{total_students:,}"
    )

    col2.metric(
        "Average Grade",
        f"{average_grade:.2f}/20"
    )

    col3.metric(
        "Highest Grade",
        f"{highest_grade:.0f}/20"
    )

    col4.metric(
        "Pass Rate",
        f"{pass_rate:.1f}%"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.plotly_chart(
            grade_distribution(df, subject),
            use_container_width=True
        )

    with right:

        chart = studytime_analysis(df)

        if chart is not None:
            st.plotly_chart(
                chart,
                use_container_width=True
            )

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(20),
        use_container_width=True
    )


# ============================================================
# 10. ACADEMIC ANALYTICS
# ============================================================

elif page == "Academic Analytics":

    st.markdown(
        '<div class="section-title">'
        'Academic Performance Analytics'
        '</div>',
        unsafe_allow_html=True
    )

    selected_grades = [
        grade for grade in ["G1", "G2", "G3"]
        if grade in df.columns
    ]

    if selected_grades:

        grade_summary = df[selected_grades].mean()

        st.subheader("Average Grade Progression")

        st.bar_chart(grade_summary)

    st.subheader("Final Grade Distribution")

    st.plotly_chart(
        grade_distribution(df, subject),
        use_container_width=True
    )

    st.subheader("Grade Statistics")

    st.dataframe(
        df["G3"].describe().to_frame(
            name="Final Grade Statistics"
        ),
        use_container_width=True
    )

    if "G3" in df.columns:

        st.subheader("Pass and Fail Distribution")

        result = pd.DataFrame({
            "Status": [
                "Pass",
                "Below threshold"
            ],
            "Students": [
                int((df["G3"] >= 10).sum()),
                int((df["G3"] < 10).sum())
            ]
        })

        st.bar_chart(
            result.set_index("Status")
        )

        st.caption(
            "Pass threshold of 10/20 is an analytical "
            "convention used in this project."
        )


# ============================================================
# 11. STUDENT INSIGHTS
# ============================================================

elif page == "Student Insights":

    st.markdown(
        '<div class="section-title">'
        'Student Demographics & Study Insights'
        '</div>',
        unsafe_allow_html=True
    )

    if "sex" in df.columns:

        st.subheader("Performance by Sex")

        sex_summary = (
            df.groupby("sex")["G3"]
            .mean()
            .reset_index()
        )

        st.bar_chart(
            sex_summary.set_index("sex")
        )

    if "age" in df.columns:

        st.subheader("Age Distribution")

        st.bar_chart(
            df["age"].value_counts().sort_index()
        )

    st.subheader("Study Time Analysis")

    chart = studytime_analysis(df)

    if chart is not None:
        st.plotly_chart(
            chart,
            use_container_width=True
        )

    st.subheader("Attendance Analysis")

    chart = absence_analysis(df)

    if chart is not None:
        st.plotly_chart(
            chart,
            use_container_width=True
        )

    st.subheader("Feature Correlation")

    chart = correlation_heatmap(df)

    if chart is not None:
        st.plotly_chart(
            chart,
            use_container_width=True
        )


# ============================================================
# 12. MACHINE LEARNING MODEL COMPARISON
# ============================================================

elif page == "ML Model Comparison":

    st.markdown(
        '<div class="section-title">'
        'Machine Learning Performance'
        '</div>',
        unsafe_allow_html=True
    )

    comparison = load_model_comparison()

    if comparison.empty:

        st.warning(
            "Run Stage 7 successfully before using this page."
        )

    else:

        selected_subject = SUBJECT_KEYS[subject]

        comparison = comparison[
            comparison["subject"] == selected_subject
        ]

        experiment = st.selectbox(
            "Prediction Experiment",
            [
                "early_prediction",
                "late_prediction"
            ]
        )

        subset = comparison[
            comparison["experiment"] == experiment
        ]

        st.subheader("Model Evaluation")

        st.dataframe(
            subset.sort_values("RMSE"),
            use_container_width=True
        )

        if not subset.empty:

            st.subheader("RMSE Comparison")

            st.bar_chart(
                subset.set_index("model")["RMSE"]
            )

            st.subheader("R² Score Comparison")

            st.bar_chart(
                subset.set_index("model")["R2"]
            )

            best = subset.sort_values(
                "RMSE"
            ).iloc[0]

            st.success(
                f"Lowest test RMSE in this comparison: "
                f"{best['model']} — {best['RMSE']:.3f}"
            )

            st.caption(
                "These are held-out test metrics from Stage 7. "
                "Because Stage 7 used test RMSE for model selection, "
                "treat these results as preliminary until the "
                "evaluation process is improved."
            )


# ============================================================
# 13. PERFORMANCE PREDICTION
# ============================================================

elif page == "Performance Prediction":

    st.markdown(
        '<div class="section-title">'
        'Student Final Grade Prediction'
        '</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Enter student information to estimate the final "
        "examination grade using a trained machine learning model."
    )

    experiment_label = st.selectbox(
        "Prediction Type",
        [
            "Early Prediction — Without G1 and G2",
            "Late Prediction — With G1 and G2"
        ]
    )

    experiment = (
        "early_prediction"
        if experiment_label.startswith("Early")
        else "late_prediction"
    )

    subject_key = SUBJECT_KEYS[subject]

    model_filename = (
        f"{subject_key}_{experiment}_best_model.joblib"
    )

    config = load_feature_config(
    subject_key,
    experiment
    )
    
    features = config.get("features", [])

    if not features:

        st.error(
            "Feature configuration not found. "
            "Please verify Stage 7 outputs."
        )

        st.stop()

    model = load_prediction_model(
        model_filename
    )

    st.subheader("Student Information")

    user_input = {}

    columns = st.columns(2)

    for index, feature in enumerate(features):

        with columns[index % 2]:

            if feature not in df.columns:

                st.warning(
                    f"Feature unavailable in dataset: {feature}"
                )

                st.stop()

            series = df[feature]

            if pd.api.types.is_numeric_dtype(series):

                values = pd.to_numeric(
                    series,
                    errors="coerce"
                ).dropna()

                if values.empty:

                    user_input[feature] = 0

                else:

                    minimum = float(values.min())
                    maximum = float(values.max())
                    default = float(values.median())

                    if minimum == maximum:

                        user_input[feature] = minimum

                    else:

                        is_integer = (
                            pd.api.types.is_integer_dtype(series)
                        )

                        if is_integer:

                            user_input[feature] = st.number_input(
                                feature,
                                min_value=int(minimum),
                                max_value=int(maximum),
                                value=int(default)
                            )

                        else:

                            user_input[feature] = st.number_input(
                                feature,
                                min_value=minimum,
                                max_value=maximum,
                                value=default,
                                format="%.2f"
                            )

            else:

                categories = (
                    series.dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                if categories:

                    user_input[feature] = st.selectbox(
                        feature,
                        categories
                    )

                else:

                    user_input[feature] = ""

    st.divider()

    if st.button(
        "Predict Final Grade",
        type="primary",
        use_container_width=True
    ):

        input_df = pd.DataFrame(
            [user_input],
            columns=features
        )

        prediction = float(
            model.predict(input_df)[0]
        )

        # Grades in this dataset range from 0 to 20.
        prediction = float(
            np.clip(prediction, 0, 20)
        )

        st.subheader("Prediction Result")

        st.metric(
            "Estimated Final Grade",
            f"{prediction:.2f}/20"
        )

        if prediction >= 10:

            st.success(
                "Estimated result: Above the project's "
                "10/20 analytical threshold."
            )

        else:

            st.warning(
                "Estimated result: Below the project's "
                "10/20 analytical threshold."
            )

        save_prediction_history({
            "timestamp": datetime.now().isoformat(
                timespec="seconds"
            ),
            "subject": subject,
            "experiment": experiment,
            "predicted_G3": round(prediction, 3)
        })

        st.caption(
            "This is a statistical estimate, not an official "
            "grade or a guaranteed academic outcome."
        )


# ============================================================
# 14. PREDICTION HISTORY
# ============================================================

elif page == "Prediction History":

    st.markdown(
        '<div class="section-title">'
        'Prediction History'
        '</div>',
        unsafe_allow_html=True
    )

    history = load_prediction_history()

    if history.empty:

        st.info(
            "No predictions have been recorded yet. "
            "Use the Performance Prediction page first."
        )

    else:

        history = history[
            history["subject"] == subject
        ]

        st.dataframe(
            history,
            use_container_width=True
        )

        st.download_button(
            "Download Prediction History",
            data=history.to_csv(index=False),
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):

            history_file = (
                HISTORY_DIR / "predictions.csv"
            )

            if history_file.exists():
                history_file.unlink()

            st.cache_data.clear()

            st.rerun()


# ============================================================
# 15. PROJECT INFORMATION
# ============================================================

elif page == "Project Information":

    st.markdown(
        '<div class="section-title">'
        'Project Information'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        """
        ## Student Performance Analysis & Academic Insights

        This project demonstrates a complete data science workflow.

        ### Technologies

        - Python
        - Pandas and NumPy
        - Matplotlib and Seaborn
        - Plotly
        - Scikit-learn
        - Streamlit
        - Joblib

        ### Development Stages

        1. Environment Setup
        2. Dataset Collection
        3. Exploratory Data Analysis
        4. Data Cleaning and Preprocessing
        5. Statistical Analysis
        6. Advanced Visualization
        7. Machine Learning
        8. Interactive Dashboard

        ### Machine Learning Algorithms

        - Linear Regression
        - Random Forest Regressor
        - Gradient Boosting Regressor

        ### Prediction Target

        Final examination grade (G3).

        ### Important Limitations

        - Predictions are estimates, not guarantees.
        - The dataset represents students from two Portuguese schools.
        - Observational patterns do not establish causation.
        - The dataset is not a universal representation of students.
        - The 10/20 pass threshold is an analytical convention.
        """
    )


# ============================================================
# 16. FOOTER
# ============================================================

st.divider()

st.caption(
    "Student Performance Intelligence | "
    "Data Science Portfolio Project | "
    "Built with Python and Streamlit"
)
