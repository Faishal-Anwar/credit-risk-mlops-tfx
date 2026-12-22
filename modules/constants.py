"""Shared constants and schema definitions for the Credit Risk TFX pipeline."""

from typing import Dict, List

# Categorical features mapped to their known cardinality (excluding OOV bucket)
CATEGORICAL_FEATURES: Dict[str, int] = {
    "person_home_ownership": 4,
    "loan_intent": 6,
    "loan_grade": 7,
    "cb_person_default_on_file": 2,
}

# Right-skewed monetary features transformed with log1p before z-score scaling
LOG_NUMERICAL_FEATURES: List[str] = [
    "person_income",
    "loan_amnt",
]

# Continuous numerical features standardized via z-score normalization
NUMERICAL_FEATURES: List[str] = [
    "person_age",
    "person_emp_length",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

LABEL_KEY: str = "loan_status"
OOV_SIZE: int = 1
DEFAULT_BATCH_SIZE: int = 128


def transformed_name(key: str) -> str:
    """Return the transformed feature name suffix used by TensorFlow Transform.

    Args:
        key: Raw feature or label column name.

    Returns:
        Feature name appended with ``_xf``.
    """
    return f"{key}_xf"
