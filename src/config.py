"""Financial assumptions, model thresholds, and file paths."""

# Basel II/III standard LGD for unsecured consumer loans
LGD: float = 0.45
BASE_RATE: float = 0.03
FUNDING_COST: float = 0.015

RISK_PREMIUM: dict[str, float] = {
    "Low": 0.010,
    "Medium": 0.030,
    "High": 0.060,
    "Very High": 0.100,
}

# Low <5%, Medium 5-15%, High 15-30%, Very High ≥30%
PD_BAND_THRESHOLDS: dict[str, float] = {
    "Low": 0.05,
    "Medium": 0.15,
    "High": 0.30,
}

# Approve <15%, Review 15-30%, Reject ≥30%
DECISION_THRESHOLDS: dict[str, float] = {
    "Approve": 0.15,
    "Review": 0.30,
}

MODEL_PATH: str = "outputs/trained_model.pkl"
METRICS_PATH: str = "outputs/model_metrics.json"
PLOTS_DIR: str = "outputs/plots"
SAMPLE_DATA_PATH: str = "data/sample_loans.csv"
TARGET_COL: str = "default"

REQUIRED_COLUMNS: list[str] = [
    "loan_amount",
    "annual_income",
    "monthly_debt_payments",
    "num_delinquencies",
    "num_overdrafts",
    "employment_years",
    "credit_utilisation",
    "home_ownership",
    "loan_purpose",
    "term_months",
]
