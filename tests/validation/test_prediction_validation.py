
from pathlib import Path

import pandas as pd
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]

PREDICTION_DIR = (
    ROOT / "reports" / "exports" / "stage7"
)


PREDICTION_FILES = [
    "math_early_prediction_predictions.csv",
    "math_late_prediction_predictions.csv",
    "portuguese_early_prediction_predictions.csv",
    "portuguese_late_prediction_predictions.csv"
]


@pytest.mark.parametrize(
    "filename",
    PREDICTION_FILES
)
def test_prediction_file_exists(filename):

    path = PREDICTION_DIR / filename

    assert path.exists()


@pytest.mark.parametrize(
    "filename",
    PREDICTION_FILES
)
def test_prediction_columns(filename):

    df = pd.read_csv(
        PREDICTION_DIR / filename
    )

    required = [
        "actual_G3",
        "predicted_G3",
        "residual"
    ]

    for column in required:

        assert column in df.columns


@pytest.mark.parametrize(
    "filename",
    PREDICTION_FILES
)
def test_prediction_values_are_finite(filename):

    df = pd.read_csv(
        PREDICTION_DIR / filename
    )

    assert np.isfinite(
        df["actual_G3"]
    ).all()

    assert np.isfinite(
        df["predicted_G3"]
    ).all()

    assert np.isfinite(
        df["residual"]
    ).all()


@pytest.mark.parametrize(
    "filename",
    PREDICTION_FILES
)
def test_residual_calculation(filename):

    df = pd.read_csv(
        PREDICTION_DIR / filename
    )

    expected = (
        df["actual_G3"] -
        df["predicted_G3"]
    )

    assert np.allclose(
        df["residual"],
        expected
    )
