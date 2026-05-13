"""Tests for src/feature_engineering.py"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.feature_engineering import build_pipeline, engineer_features, get_feature_columns


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Minimal valid DataFrame matching the project's raw schema."""
    return pd.DataFrame({
        "loan_amount": [10_000.0, 25_000.0, 5_000.0],
        "term_months": [36, 60, 12],
        "annual_income": [60_000.0, 40_000.0, 80_000.0],
        "employment_years": [5, 0, 10],
        "home_ownership": ["RENT", "MORTGAGE", "OWN"],
        "loan_purpose": ["debt_consolidation", "credit_card", "personal"],
        "num_delinquencies": [0, 3, 1],
        "num_credit_lines": [5, 8, 12],
        "num_overdrafts": [0, 4, 1],
        "monthly_debt_payments": [500.0, 1_200.0, 300.0],
        "credit_utilisation": [0.20, 0.85, 0.10],
        "default": [0, 1, 0],
    })


class TestEngineerFeatures:
    def test_derived_columns_are_added(self, sample_df):
        result = engineer_features(sample_df)
        expected = [
            "debt_to_income_ratio",
            "loan_to_income_ratio",
            "repayment_burden",
            "prior_delinquency_flag",
            "overdraft_frequency",
            "income_stability_score",
        ]
        for col in expected:
            assert col in result.columns, f"Missing column: {col}"

    def test_prior_delinquency_flag_is_binary(self, sample_df):
        result = engineer_features(sample_df)
        assert set(result["prior_delinquency_flag"].unique()).issubset({0, 1})

    def test_debt_to_income_ratio_formula(self, sample_df):
        result = engineer_features(sample_df)
        expected = sample_df["monthly_debt_payments"] / (sample_df["annual_income"] / 12)
        pd.testing.assert_series_equal(
            result["debt_to_income_ratio"],
            expected.clip(0, 5).rename("debt_to_income_ratio"),
            check_names=True,
        )

    def test_income_stability_score_bounds(self, sample_df):
        result = engineer_features(sample_df)
        score = result["income_stability_score"]
        assert (score >= 0).all() and (score < 1).all()

    def test_no_nans_in_derived_features(self, sample_df):
        result = engineer_features(sample_df)
        derived = [
            "debt_to_income_ratio", "loan_to_income_ratio", "repayment_burden",
            "prior_delinquency_flag", "overdraft_frequency", "income_stability_score",
        ]
        assert not result[derived].isnull().any().any(), "NaN found in derived features"

    def test_original_columns_preserved(self, sample_df):
        result = engineer_features(sample_df)
        for col in sample_df.columns:
            assert col in result.columns


class TestBuildPipeline:
    def test_pipeline_fits_and_predicts(self, sample_df):
        df_eng = engineer_features(sample_df)
        numeric, categorical = get_feature_columns(df_eng, "default")
        model = LogisticRegression(max_iter=500)
        pipeline = build_pipeline(model, numeric, categorical)

        X = df_eng.drop(columns=["default"])
        y = df_eng["default"]
        pipeline.fit(X, y)
        proba = pipeline.predict_proba(X)

        assert proba.shape == (3, 2)
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_pipeline_handles_missing_values(self, sample_df):
        sample_df = sample_df.copy()
        sample_df.loc[0, "credit_utilisation"] = np.nan
        sample_df.loc[1, "home_ownership"] = np.nan

        df_eng = engineer_features(sample_df)
        numeric, categorical = get_feature_columns(df_eng, "default")
        model = LogisticRegression(max_iter=500)
        pipeline = build_pipeline(model, numeric, categorical)

        X = df_eng.drop(columns=["default"])
        y = df_eng["default"]
        pipeline.fit(X, y)
        pipeline.predict_proba(X)  # should not raise
