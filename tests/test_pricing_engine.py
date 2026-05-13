"""Tests for src/pricing_engine.py"""

import pytest

from src.pricing_engine import (
    assign_risk_band,
    credit_decision,
    expected_loss,
    recommend_rate,
)


class TestExpectedLoss:
    def test_basic_formula(self):
        assert expected_loss(0.10, 0.45, 10_000) == pytest.approx(450.0)

    def test_zero_pd_gives_zero_el(self):
        assert expected_loss(0.0, 0.45, 50_000) == 0.0

    def test_full_pd_gives_lgd_times_ead(self):
        assert expected_loss(1.0, 0.45, 20_000) == pytest.approx(9_000.0)

    def test_pd_clipped_above_one(self):
        assert expected_loss(1.5, 0.45, 10_000) == pytest.approx(4_500.0)

    def test_pd_clipped_below_zero(self):
        assert expected_loss(-0.5, 0.45, 10_000) == 0.0

    def test_zero_ead_gives_zero_el(self):
        assert expected_loss(0.5, 0.45, 0.0) == 0.0


class TestAssignRiskBand:
    def test_low_band(self):
        assert assign_risk_band(0.04) == "Low"

    def test_medium_band(self):
        assert assign_risk_band(0.10) == "Medium"

    def test_high_band(self):
        assert assign_risk_band(0.20) == "High"

    def test_very_high_band(self):
        assert assign_risk_band(0.35) == "Very High"

    def test_exact_low_boundary(self):
        # 0.05 is the boundary — should be Medium (>= Low threshold)
        assert assign_risk_band(0.05) == "Medium"

    def test_exact_medium_boundary(self):
        assert assign_risk_band(0.15) == "High"

    def test_exact_high_boundary(self):
        assert assign_risk_band(0.30) == "Very High"

    def test_zero_pd(self):
        assert assign_risk_band(0.0) == "Low"

    def test_one_pd(self):
        assert assign_risk_band(1.0) == "Very High"


class TestCreditDecision:
    def test_approve(self):
        assert credit_decision(0.05) == "Approve"

    def test_review(self):
        assert credit_decision(0.20) == "Review"

    def test_reject(self):
        assert credit_decision(0.40) == "Reject"

    def test_exact_approve_boundary(self):
        # PD = 0.15 → should be Review (not Approve)
        assert credit_decision(0.15) == "Review"

    def test_exact_review_boundary(self):
        assert credit_decision(0.30) == "Reject"


class TestRecommendRate:
    def test_returns_all_required_keys(self):
        result = recommend_rate(0.05, 10_000)
        expected_keys = {"pd", "expected_loss", "el_margin", "risk_band",
                         "risk_premium", "recommended_rate", "decision"}
        assert expected_keys == set(result.keys())

    def test_rate_is_positive(self):
        result = recommend_rate(0.10, 20_000)
        assert result["recommended_rate"] > 0

    def test_higher_pd_yields_higher_rate(self):
        low_risk = recommend_rate(0.03, 10_000)
        high_risk = recommend_rate(0.35, 10_000)
        assert high_risk["recommended_rate"] > low_risk["recommended_rate"]

    def test_rate_components_sum(self):
        result = recommend_rate(0.10, 10_000, lgd=0.45, base_rate=0.03, funding_cost=0.015)
        expected = 0.03 + 0.015 + result["el_margin"] + result["risk_premium"]
        assert result["recommended_rate"] == pytest.approx(expected, rel=1e-3)

    def test_decision_consistent_with_pd(self):
        assert recommend_rate(0.05, 10_000)["decision"] == "Approve"
        assert recommend_rate(0.20, 10_000)["decision"] == "Review"
        assert recommend_rate(0.50, 10_000)["decision"] == "Reject"

    def test_band_consistent_with_pd(self):
        assert recommend_rate(0.03, 10_000)["risk_band"] == "Low"
        assert recommend_rate(0.10, 10_000)["risk_band"] == "Medium"
        assert recommend_rate(0.25, 10_000)["risk_band"] == "High"
        assert recommend_rate(0.40, 10_000)["risk_band"] == "Very High"
