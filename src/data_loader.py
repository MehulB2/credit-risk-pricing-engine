"""Load, validate, and clean loan data for the credit risk pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split

from src.config import REQUIRED_COLUMNS, SAMPLE_DATA_PATH, TARGET_COL

# Explicitly cast these to numeric — pandas can mis-infer certain column names as dates
_NUMERIC_COLS = [
    "loan_amount",
    "term_months",
    "annual_income",
    "employment_years",
    "num_delinquencies",
    "num_credit_lines",
    "num_overdrafts",
    "monthly_debt_payments",
    "credit_utilisation",
]


def load_data(path: Optional[str] = None) -> pd.DataFrame:
    if path is None:
        root = Path(__file__).parent.parent
        path = str(root / SAMPLE_DATA_PATH)
        logger.info("No path provided — loading bundled sample data.")

    if not Path(path).exists():
        raise FileNotFoundError(f"Data file not found: '{path}'")

    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df):,} rows × {df.shape[1]} cols from '{path}'")
    return df


def validate_columns(df: pd.DataFrame, required: list[str] = REQUIRED_COLUMNS) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required column(s): {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Drop anything that would leak the outcome into the feature set
    leakage_cols = ["loan_status", "chargeoff_date", "repayment_status", "paid_at"]
    df.drop(columns=[c for c in leakage_cols if c in df.columns], inplace=True)

    for col in _NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df.drop_duplicates(inplace=True)

    before = len(df)
    if TARGET_COL in df.columns:
        df = df.dropna(subset=[TARGET_COL])
        df[TARGET_COL] = df[TARGET_COL].astype(int)
    if len(df) != before:
        logger.warning(f"Dropped {before - len(df)} rows with missing target.")

    logger.info(f"Clean data: {len(df):,} rows ready for feature engineering.")
    return df


def split_data(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X = df.drop(columns=[target_col])
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    logger.info(
        f"Split → train: {len(X_train):,}  test: {len(X_test):,}  "
        f"(default rate train={y_train.mean():.1%}, test={y_test.mean():.1%})"
    )
    return X_train, X_test, y_train, y_test
