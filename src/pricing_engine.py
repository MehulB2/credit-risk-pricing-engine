"""Expected loss calculation, risk banding, and loan pricing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    BASE_RATE,
    DECISION_THRESHOLDS,
    FUNDING_COST,
    LGD,
    PD_BAND_THRESHOLDS,
    RISK_PREMIUM,
    TARGET_COL,
)


def expected_loss(pd_value: float, lgd: float = LGD, ead: float = 1.0) -> float:
    """EL = PD × LGD × EAD"""
    pd_value = float(np.clip(pd_value, 0.0, 1.0))
    lgd = float(np.clip(lgd, 0.0, 1.0))
    ead = max(float(ead), 0.0)
    return pd_value * lgd * ead


def assign_risk_band(pd_value: float) -> str:
    pd_value = float(np.clip(pd_value, 0.0, 1.0))
    if pd_value < PD_BAND_THRESHOLDS["Low"]:
        return "Low"
    elif pd_value < PD_BAND_THRESHOLDS["Medium"]:
        return "Medium"
    elif pd_value < PD_BAND_THRESHOLDS["High"]:
        return "High"
    return "Very High"


def credit_decision(pd_value: float) -> str:
    if pd_value < DECISION_THRESHOLDS["Approve"]:
        return "Approve"
    elif pd_value < DECISION_THRESHOLDS["Review"]:
        return "Review"
    return "Reject"


def recommend_rate(
    pd_value: float,
    ead: float,
    lgd: float = LGD,
    base_rate: float = BASE_RATE,
    funding_cost: float = FUNDING_COST,
) -> dict[str, object]:
    """Rate = base_rate + funding_cost + EL_margin + risk_premium"""
    band = assign_risk_band(pd_value)
    el = expected_loss(pd_value, lgd, ead)
    el_margin = el / ead if ead > 0 else 0.0
    risk_prem = RISK_PREMIUM[band]
    rate = base_rate + funding_cost + el_margin + risk_prem

    return {
        "pd": round(pd_value, 4),
        "expected_loss": round(el, 2),
        "el_margin": round(el_margin, 4),
        "risk_band": band,
        "risk_premium": risk_prem,
        "recommended_rate": round(rate, 4),
        "decision": credit_decision(pd_value),
    }


def score_portfolio(
    df: pd.DataFrame,
    model: object,
    ead_col: str = "loan_amount",
    lgd: float = LGD,
    base_rate: float = BASE_RATE,
    funding_cost: float = FUNDING_COST,
) -> pd.DataFrame:
    X = df.drop(columns=[TARGET_COL], errors="ignore")
    pds = model.predict_proba(X)[:, 1]
    eads = df[ead_col].values if ead_col in df.columns else np.ones(len(df))

    rows = [recommend_rate(pd_v, ead, lgd, base_rate, funding_cost)
            for pd_v, ead in zip(pds, eads)]

    return df.reset_index(drop=True).join(pd.DataFrame(rows))
