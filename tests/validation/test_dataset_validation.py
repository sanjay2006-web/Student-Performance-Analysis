
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"

DATASETS = {
    "math": DATA_DIR / "cleaned_math.csv",
    "portuguese": DATA_DIR / "cleaned_portuguese.csv"
}


@pytest.fixture
def datasets():

    loaded = {}

    for subject, path in DATASETS.items():

        assert path.exists(), (
            f"{subject} dataset not found: {path}"
        )

        loaded[subject] = pd.read_csv(path)

    return loaded


def test_both_datasets_exist(datasets):

    assert "math" in datasets
    assert "portuguese" in datasets


@pytest.mark.parametrize(
    "subject",
    ["math", "portuguese"]
)
def test_required_grade_columns(datasets, subject):

    df = datasets[subject]

    required = ["G1", "G2", "G3"]

    for column in required:

        assert column in df.columns, (
            f"{column} missing from {subject}"
        )


@pytest.mark.parametrize(
    "subject",
    ["math", "portuguese"]
)
def test_dataset_not_empty(datasets, subject):

    assert len(datasets[subject]) > 0


@pytest.mark.parametrize(
    "subject",
    ["math", "portuguese"]
)
def test_final_grade_validity(datasets, subject):

    df = datasets[subject]

    grades = pd.to_numeric(
        df["G3"],
        errors="coerce"
    )

    assert grades.notna().all()

    assert grades.between(0, 20).all()


@pytest.mark.parametrize(
    "subject",
    ["math", "portuguese"]
)
def test_target_has_no_missing_values(datasets, subject):

    assert datasets[subject]["G3"].notna().all()


@pytest.mark.parametrize(
    "subject",
    ["math", "portuguese"]
)
def test_dataset_has_sufficient_rows(datasets, subject):

    assert len(datasets[subject]) >= 100


@pytest.mark.parametrize(
    "subject",
    ["math", "portuguese"]
)
def test_no_duplicate_column_names(datasets, subject):

    columns = datasets[subject].columns.tolist()

    assert len(columns) == len(set(columns))
