
from pathlib import Path
import json

import joblib
import pandas as pd
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = (
    ROOT / "src" / "student_performance" /
    "models" / "saved_models"
)

REPORT_DIR = ROOT / "reports" / "exports" / "stage7"


MODEL_CONFIGS = [
    ("math", "early_prediction"),
    ("math", "late_prediction"),
    ("portuguese", "early_prediction"),
    ("portuguese", "late_prediction")
]


@pytest.mark.parametrize(
    "subject,experiment",
    MODEL_CONFIGS
)
def test_model_file_exists(subject, experiment):

    filename = (
        f"{subject}_{experiment}_best_model.joblib"
    )

    assert (MODEL_DIR / filename).exists()


@pytest.mark.parametrize(
    "subject,experiment",
    MODEL_CONFIGS
)
def test_feature_configuration_exists(subject, experiment):

    filename = (
        f"{subject}_{experiment}_features.json"
    )

    path = REPORT_DIR / filename

    assert path.exists()

    with open(path, "r", encoding="utf-8") as file:

        config = json.load(file)

    assert config["target"] == "G3"

    assert len(config["features"]) > 0


@pytest.mark.parametrize(
    "subject,experiment",
    MODEL_CONFIGS
)
def test_model_can_load(subject, experiment):

    filename = (
        f"{subject}_{experiment}_best_model.joblib"
    )

    model = joblib.load(
        MODEL_DIR / filename
    )

    assert model is not None


@pytest.mark.parametrize(
    "subject,experiment",
    MODEL_CONFIGS
)
def test_model_produces_valid_predictions(
    subject,
    experiment
):

    model_filename = (
        f"{subject}_{experiment}_best_model.joblib"
    )

    config_filename = (
        f"{subject}_{experiment}_features.json"
    )

    model = joblib.load(
        MODEL_DIR / model_filename
    )

    with open(
        REPORT_DIR / config_filename,
        "r",
        encoding="utf-8"
    ) as file:

        config = json.load(file)

    data_path = (
        ROOT / "data" / "processed" /
        f"cleaned_{subject}.csv"
    )

    df = pd.read_csv(data_path)

    features = config["features"]

    sample = df[features].head(5)

    predictions = model.predict(sample)

    assert len(predictions) == len(sample)

    assert np.isfinite(predictions).all()
