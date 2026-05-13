"""Feature engineering: derived credit risk features and sklearn preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute derived features and return the enriched DataFrame."""
    df = df.copy()
    monthly_income = df["annual_income"] / 12

    df["debt_to_income_ratio"] = (df["monthly_debt_payments"] / monthly_income).clip(0, 5)
    df["loan_to_income_ratio"] = (df["loan_amount"] / df["annual_income"]).clip(0, 10)

    # Flat amortisation proxy: loan / term / monthly income
    df["repayment_burden"] = (df["loan_amount"] / df["term_months"] / monthly_income).clip(0, 5)

    df["prior_delinquency_flag"] = (df["num_delinquencies"] > 0).astype(int)
    df["overdraft_frequency"] = (df["num_overdrafts"] / 12).clip(0, None)

    # Diminishing-returns transform: 0→1 yr of tenure matters more than 15→16 yr
    df["income_stability_score"] = df["employment_years"] / (df["employment_years"] + 1)

    logger.debug(f"Feature engineering complete — {df.shape[1]} columns total.")
    return df


def _get_feature_columns(
    df: pd.DataFrame,
    target_col: str = "default",
    drop_cols: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    exclude = {target_col} | set(drop_cols or []) | {"loan_id"}
    remaining = [c for c in df.columns if c not in exclude]
    numeric = df[remaining].select_dtypes(include=[np.number]).columns.tolist()
    categorical = df[remaining].select_dtypes(exclude=[np.number]).columns.tolist()
    return numeric, categorical


def build_pipeline(
    model: object,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> Pipeline:
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def get_feature_columns(
    df: pd.DataFrame,
    target_col: str = "default",
) -> tuple[list[str], list[str]]:
    return _get_feature_columns(df, target_col=target_col)
