
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[2]


def test_dashboard_file_exists():

    path = ROOT / "dashboard" / "app.py"

    assert path.exists()


def test_dashboard_chart_component_exists():

    path = (
        ROOT / "dashboard" /
        "components" / "charts.py"
    )

    assert path.exists()


def test_stage7_comparison_report_exists():

    path = (
        ROOT / "reports" / "exports" /
        "stage7" / "model_comparison.csv"
    )

    assert path.exists()


def test_model_comparison_report():

    path = (
        ROOT / "reports" / "exports" /
        "stage7" / "model_comparison.csv"
    )

    df = pd.read_csv(path)

    required = [
        "subject",
        "experiment",
        "model",
        "MAE",
        "RMSE",
        "R2"
    ]

    for column in required:

        assert column in df.columns


def test_all_subject_experiments_present():

    path = (
        ROOT / "reports" / "exports" /
        "stage7" / "model_comparison.csv"
    )

    df = pd.read_csv(path)

    expected = {
        ("math", "early_prediction"),
        ("math", "late_prediction"),
        ("portuguese", "early_prediction"),
        ("portuguese", "late_prediction")
    }

    actual = set(
        zip(
            df["subject"],
            df["experiment"]
        )
    )

    assert expected.issubset(actual)


def test_requirements_file_exists():

    assert (ROOT / "requirements.txt").exists()


def test_project_readme_exists():

    assert (ROOT / "README.md").exists()
