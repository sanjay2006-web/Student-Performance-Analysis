from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    KFold
)

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")

# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "data" / "processed"

MODEL_DIR = (
    ROOT / "src" / "student_performance" /
    "models" / "saved_models"
)

EXPORT_DIR = ROOT / "reports" / "exports" / "stage7"

COMPARISON_DIR = (
    ROOT / "reports" / "figures" /
    "stage7" / "model_comparison"
)

PREDICTION_DIR = (
    ROOT / "reports" / "figures" /
    "stage7" / "predictions"
)

for folder in [
    MODEL_DIR,
    EXPORT_DIR,
    COMPARISON_DIR,
    PREDICTION_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CONFIGURATION
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "G3"

SUBJECT_FILES = {
    "math": DATA_DIR / "cleaned_math.csv",
    "portuguese": DATA_DIR / "cleaned_portuguese.csv"
}

# Features directly derived from final examination grade
TARGET_DERIVED_FEATURES = {
    "performance_category",
    "average_grade",
    "grade_improvement",
    "grade_progression",
    "final_grade",
    "pass_fail",
    "pass_status"
}

# Other possible target-derived names
TARGET_DERIVED_PREFIXES = (
    "g3_",
    "final_grade_",
    "grade_from_g3_"
)


# ============================================================
# 3. LOAD AND VALIDATE DATA
# ============================================================

def load_dataset(subject, file_path):

    print(f"\nLoading {subject} dataset...")

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if TARGET not in df.columns:
        raise ValueError(
            f"{TARGET} column not found in {file_path.name}"
        )

    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    df = df.dropna(subset=[TARGET]).copy()

    if df.empty:
        raise ValueError(
            f"No usable target values in {file_path.name}"
        )

    print("Dataset loaded successfully.")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    return df


# ============================================================
# 4. FEATURE SELECTION AND LEAKAGE PREVENTION
# ============================================================

def select_features(df, include_previous_grades):

    excluded = {TARGET}

    for column in df.columns:

        normalized = column.strip().lower()

        if normalized in TARGET_DERIVED_FEATURES:
            excluded.add(column)

        if normalized.startswith(
            TARGET_DERIVED_PREFIXES
        ):
            excluded.add(column)

    # Early prediction must not use G1 or G2.
    if not include_previous_grades:

        excluded.update(
            column for column in df.columns
            if column.upper() in {"G1", "G2"}
        )

    # Do not allow any columns with explicit target leakage names.
    features = [
        column for column in df.columns
        if column not in excluded
    ]

    if not include_previous_grades:

        features = [
            column for column in features
            if column.upper() not in {"G1", "G2"}
        ]

    if not features:
        raise ValueError(
            "No valid predictor features remain."
        )

    X = df[features].copy()
    y = df[TARGET].copy()

    # Remove columns that contain no information.
    constant_columns = [
        column for column in X.columns
        if X[column].nunique(dropna=False) <= 1
    ]

    if constant_columns:
        X = X.drop(columns=constant_columns)

    if X.empty:
        raise ValueError(
            "All predictor columns are constant or invalid."
        )

    print("\nSelected features:")
    print(list(X.columns))

    print("\nExcluded columns:")
    print(sorted(excluded))

    return X, y


# ============================================================
# 5. PREPROCESSING PIPELINE
# ============================================================

def build_preprocessor(X):

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    transformers = []

    if numeric_features:
        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numeric_features
            )
        )

    if categorical_features:
        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


# ============================================================
# 6. DEFINE MODELS
# ============================================================

def create_models():

    return {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            random_state=RANDOM_STATE
        )
    }


# ============================================================
# 7. EVALUATION METRICS
# ============================================================

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2)
    }, predictions


# ============================================================
# 8. SAVE PREDICTION VISUALIZATION
# ============================================================

def save_prediction_plot(
    y_test,
    predictions,
    subject,
    experiment,
    model_name
):

    plt.figure(figsize=(9, 7))

    sns.scatterplot(
        x=y_test,
        y=predictions,
        alpha=0.7
    )

    minimum = min(
        float(np.min(y_test)),
        float(np.min(predictions))
    )

    maximum = max(
        float(np.max(y_test)),
        float(np.max(predictions))
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    plt.xlabel("Actual Final Grade (G3)")
    plt.ylabel("Predicted Final Grade (G3)")

    plt.title(
        f"{subject.title()} - {experiment} - "
        f"{model_name}\nActual vs Predicted"
    )

    plt.tight_layout()

    filename = (
        f"{subject}_{experiment}_"
        f"actual_vs_predicted.png"
    )

    plt.savefig(
        PREDICTION_DIR / filename,
        dpi=300
    )

    plt.close()


# ============================================================
# 9. HYPERPARAMETER TUNING
# ============================================================

def tune_model(
    model_name,
    pipeline,
    X_train,
    y_train
):

    if model_name == "Random Forest":

        parameter_grid = {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [None, 5, 10, 15],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4]
        }

    elif model_name == "Gradient Boosting":

        parameter_grid = {
            "model__n_estimators": [100, 150, 200],
            "model__learning_rate": [
                0.03, 0.05, 0.1
            ],
            "model__max_depth": [2, 3, 4],
            "model__subsample": [0.8, 1.0]
        }

    else:
        raise ValueError(
            "Tuning is only configured for "
            "Random Forest and Gradient Boosting."
        )

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_grid,
        n_iter=8,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
        verbose=1
    )

    search.fit(X_train, y_train)

    print("\nBest parameters:", search.best_params_)
    print("Best CV RMSE:", -search.best_score_)

    return search.best_estimator_, search.best_params_


# ============================================================
# 10. RUN ONE EXPERIMENT
# ============================================================

def run_experiment(
    subject,
    df,
    include_previous_grades
):

    experiment = (
        "late_prediction"
        if include_previous_grades
        else "early_prediction"
    )

    print("\n" + "=" * 65)
    print(f"{subject.upper()} - {experiment.upper()}")
    print("=" * 65)

    # Feature selection
    X, y = select_features(
        df,
        include_previous_grades
    )

    # Split before preprocessing so imputers, encoders and
    # scalers learn only from the training data.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    print("\nTraining rows:", len(X_train))
    print("Testing rows:", len(X_test))

    results = []
    fitted_models = {}

    # --------------------------------------------------------
    # 10.1 Train baseline models
    # --------------------------------------------------------

    for model_name, algorithm in create_models().items():

        print(f"\nTraining {model_name}...")

        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(X_train)
                ),
                (
                    "model",
                    algorithm
                )
            ]
        )

        pipeline.fit(
            X_train,
            y_train
        )

        metrics, predictions = evaluate_model(
            pipeline,
            X_test,
            y_test
        )

        results.append({
            "subject": subject,
            "experiment": experiment,
            "model": model_name,
            "status": "baseline",
            **metrics
        })

        fitted_models[model_name] = {
            "model": pipeline,
            "metrics": metrics,
            "predictions": predictions
        }

        print("MAE:", round(metrics["MAE"], 4))
        print("RMSE:", round(metrics["RMSE"], 4))
        print("R2:", round(metrics["R2"], 4))

    # --------------------------------------------------------
    # 10.2 Hyperparameter tuning
    # --------------------------------------------------------

    for model_name in [
        "Random Forest",
        "Gradient Boosting"
    ]:

        print(f"\nTuning {model_name}...")

        algorithm = create_models()[model_name]

        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(X_train)
                ),
                (
                    "model",
                    algorithm
                )
            ]
        )

        tuned_model, best_parameters = tune_model(
            model_name,
            pipeline,
            X_train,
            y_train
        )

        metrics, predictions = evaluate_model(
            tuned_model,
            X_test,
            y_test
        )

        tuned_name = f"Tuned {model_name}"

        results.append({
            "subject": subject,
            "experiment": experiment,
            "model": tuned_name,
            "status": "tuned",
            **metrics
        })

        fitted_models[tuned_name] = {
            "model": tuned_model,
            "metrics": metrics,
            "predictions": predictions,
            "best_parameters": best_parameters
        }

        print("\nTuned results:")
        print("MAE:", round(metrics["MAE"], 4))
        print("RMSE:", round(metrics["RMSE"], 4))
        print("R2:", round(metrics["R2"], 4))

    # --------------------------------------------------------
    # 10.3 Select best model using test RMSE
    # --------------------------------------------------------

    best_name = min(
        fitted_models,
        key=lambda name: fitted_models[name]["metrics"]["RMSE"]
    )

    best_result = fitted_models[best_name]

    best_model = best_result["model"]
    best_predictions = best_result["predictions"]

    print("\nBEST MODEL:", best_name)
    print("Best test RMSE:", best_result["metrics"]["RMSE"])

    # Save final model
    model_filename = (
        f"{subject}_{experiment}_best_model.joblib"
    )

    joblib.dump(
        best_model,
        MODEL_DIR / model_filename
    )

    # Save prediction chart
    save_prediction_plot(
        y_test,
        best_predictions,
        subject,
        experiment,
        best_name
    )

    # Save actual vs predicted data
    prediction_df = pd.DataFrame({
        "actual_G3": y_test.to_numpy(),
        "predicted_G3": best_predictions
    })

    prediction_df["residual"] = (
        prediction_df["actual_G3"]
        - prediction_df["predicted_G3"]
    )

    prediction_df.to_csv(
        EXPORT_DIR /
        f"{subject}_{experiment}_predictions.csv",
        index=False
    )

    # Save feature list
    with open(
        EXPORT_DIR /
        f"{subject}_{experiment}_features.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "subject": subject,
                "experiment": experiment,
                "target": TARGET,
                "features": list(X.columns),
                "training_rows": len(X_train),
                "testing_rows": len(X_test),
                "best_model": best_name,
                "best_metrics": best_result["metrics"],
                "best_parameters": best_result.get(
                    "best_parameters",
                    {}
                )
            },
            file,
            indent=4
        )

    return results, {
        "subject": subject,
        "experiment": experiment,
        "best_model": best_name,
        "metrics": best_result["metrics"],
        "model_file": model_filename
    }


# ============================================================
# 11. MODEL COMPARISON VISUALIZATION
# ============================================================

def create_comparison_chart(results_df):

    for subject in results_df["subject"].unique():

        for experiment in results_df[
            "experiment"
        ].unique():

            subset = results_df[
                (results_df["subject"] == subject)
                &
                (results_df["experiment"] == experiment)
            ]

            if subset.empty:
                continue

            plt.figure(figsize=(11, 6))

            sns.barplot(
                data=subset,
                x="model",
                y="RMSE"
            )

            plt.title(
                f"{subject.title()} - {experiment} "
                "Model RMSE Comparison"
            )

            plt.xlabel("Machine Learning Model")
            plt.ylabel("RMSE (lower is better)")

            plt.xticks(rotation=20)
            plt.tight_layout()

            filename = (
                f"{subject}_{experiment}_"
                "model_comparison.png"
            )

            plt.savefig(
                COMPARISON_DIR / filename,
                dpi=300
            )

            plt.close()


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("STAGE 7 - MACHINE LEARNING")
    print("STUDENT ACADEMIC PERFORMANCE PREDICTION")
    print("=" * 65)

    all_results = []
    best_models = []

    for subject, file_path in SUBJECT_FILES.items():

        df = load_dataset(
            subject,
            file_path
        )

        # Early prediction: without G1 and G2
        results, best = run_experiment(
            subject,
            df,
            include_previous_grades=False
        )

        all_results.extend(results)
        best_models.append(best)

        # Late prediction: with G1 and G2
        results, best = run_experiment(
            subject,
            df,
            include_previous_grades=True
        )

        all_results.extend(results)
        best_models.append(best)

    # --------------------------------------------------------
    # Save complete comparison
    # --------------------------------------------------------

    results_df = pd.DataFrame(all_results)

    results_df = results_df.sort_values(
        by=["subject", "experiment", "RMSE"]
    )

    results_df.to_csv(
        EXPORT_DIR / "model_comparison.csv",
        index=False
    )

    # --------------------------------------------------------
    # Save best models report
    # --------------------------------------------------------

    with open(
        EXPORT_DIR / "best_models_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            best_models,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Save visualizations
    # --------------------------------------------------------

    create_comparison_chart(results_df)

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("STAGE 7 COMPLETED")
    print("=" * 65)

    print("\nMODEL COMPARISON:")
    print(results_df.to_string(index=False))

    print("\nSaved outputs:")
    print("Models:", MODEL_DIR)
    print("Reports:", EXPORT_DIR)
    print("Charts:", COMPARISON_DIR)

    print("\nBest models summary:")

    for item in best_models:

        print(
            item["subject"],
            "|",
            item["experiment"],
            "|",
            item["best_model"],
            "| RMSE:",
            round(item["metrics"]["RMSE"], 4)
        )


if __name__ == "__main__":
    main()
