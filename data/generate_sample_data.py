"""
Generates a realistic synthetic loan dataset with 5,000 rows.

Default probability is a logistic function of key credit risk drivers so
the resulting dataset yields a meaningful AUC (~0.75–0.80).  Run directly:

    python data/generate_sample_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
N = 5_000
OUT = Path(__file__).parent / "sample_loans.csv"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def generate(n: int = N) -> pd.DataFrame:
    loan_amount = RNG.uniform(5_000, 50_000, n).round(2)
    term_months = RNG.choice([12, 24, 36, 48, 60], n)
    annual_income = RNG.uniform(20_000, 150_000, n).round(2)
    employment_years = RNG.integers(0, 21, n)
    home_ownership = RNG.choice(["RENT", "OWN", "MORTGAGE"], n, p=[0.45, 0.20, 0.35])
    loan_purpose = RNG.choice(
        ["debt_consolidation", "credit_card", "home_improvement", "personal"],
        n,
        p=[0.40, 0.30, 0.15, 0.15],
    )
    num_delinquencies = RNG.integers(0, 6, n)
    num_credit_lines = RNG.integers(1, 21, n)
    num_overdrafts = RNG.integers(0, 11, n)
    monthly_debt_payments = (annual_income / 12 * RNG.uniform(0.05, 0.60, n)).round(2)
    credit_utilisation = RNG.uniform(0.0, 1.0, n).round(4)

    # Default probability — logistic regression on key risk signals.
    # Intercept is calibrated so mean PD ≈ 25% (realistic unsecured consumer default rate).
    # Coefficients are scaled to each feature's natural range so no single variable dominates.
    monthly_income = annual_income / 12
    dti = monthly_debt_payments / monthly_income  # debt-to-income (range ~0.05–0.60)

    logit = (
        -4.8                               # intercept, calibrated for ~25% default rate
        + 3.5 * credit_utilisation         # range 0–1 → contribution 0–3.5
        + 0.30 * num_delinquencies         # range 0–5 → contribution 0–1.5
        + 0.15 * num_overdrafts            # range 0–10 → contribution 0–1.5
        + 2.0 * dti                        # range 0.05–0.60 → contribution 0.1–1.2
        - 0.04 * employment_years          # range 0–20 → contribution 0 to -0.8
        - 0.30 * (home_ownership == "MORTGAGE")  # homeowners slightly lower risk
        + RNG.normal(0, 0.5, n)            # idiosyncratic noise
    )

    pd_true = _sigmoid(logit)
    default = (RNG.uniform(0, 1, n) < pd_true).astype(int)

    df = pd.DataFrame(
        {
            "loan_id": [f"L{i:05d}" for i in range(1, n + 1)],
            "loan_amount": loan_amount,
            "term_months": term_months,
            "annual_income": annual_income,
            "employment_years": employment_years,
            "home_ownership": home_ownership,
            "loan_purpose": loan_purpose,
            "num_delinquencies": num_delinquencies,
            "num_credit_lines": num_credit_lines,
            "num_overdrafts": num_overdrafts,
            "monthly_debt_payments": monthly_debt_payments,
            "credit_utilisation": credit_utilisation,
            "default": default,
        }
    )

    default_rate = default.mean()
    print(f"Generated {n:,} rows  |  default rate: {default_rate:.1%}")
    return df


if __name__ == "__main__":
    df = generate()
    df.to_csv(OUT, index=False)
    print(f"Saved → {OUT}")
