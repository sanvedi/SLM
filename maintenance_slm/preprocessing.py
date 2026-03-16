"""Data preprocessing utilities for the maintenance prediction model."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "operating_hours",
    "temperature_c",
    "vibration_mm_s",
    "pressure_psi",
    "rpm",
    "power_kw",
    "oil_quality",
    "equipment_age_years",
    "previous_failures",
]

TARGET_COLUMN = "maintenance_required"


def load_and_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """Split a maintenance DataFrame into train/test sets with scaling.

    Args:
        df: DataFrame containing feature columns and the target column.
        test_size: Fraction of data reserved for testing.
        random_state: Random seed for reproducible splits.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test, scaler).
    """
    X = df[FEATURE_COLUMNS].values
    y = df[TARGET_COLUMN].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler
