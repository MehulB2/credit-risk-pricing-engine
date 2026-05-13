"""Feature importance, SHAP values, and plain-English borrower explanations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger


def _get_feature_names(pipeline: object) -> list[str]:
    preprocessor = pipeline.named_steps["preprocessor"]
    names: list[str] = []
    for name, transformer, cols in preprocessor.transformers_:
        if name == "remainder":
            continue
        if hasattr(transformer, "get_feature_names_out"):
            names.extend(transformer.get_feature_names_out(cols).tolist())
        else:
            last_step = transformer.steps[-1][1]
            if hasattr(last_step, "get_feature_names_out"):
                names.extend(last_step.get_feature_names_out(cols).tolist())
            else:
                names.extend(cols)
    return names


def feature_importance(pipeline: object) -> pd.DataFrame:
    model = pipeline.named_steps["model"]
    feature_names = _get_feature_names(pipeline)

    if hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    elif hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        raise ValueError(f"Model type {type(model)} does not expose importances.")

    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    total = df["importance"].sum()
    if total > 0:
        df["importance_pct"] = df["importance"] / total
    return df


def compute_shap_values(
    pipeline: object,
    X: pd.DataFrame,
    max_rows: int = 500,
) -> tuple[object, object]:
    try:
        import shap
    except ImportError:
        raise ImportError("shap is required: pip install shap")

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    X_sample = X.sample(min(max_rows, len(X)), random_state=42) if len(X) > max_rows else X
    X_transformed = preprocessor.transform(X_sample)

    explainer = shap.Explainer(model, X_transformed)
    shap_vals = explainer(X_transformed)

    logger.info(f"SHAP values computed for {len(X_sample)} rows.")
    return explainer, shap_vals


def explain_borrower(
    shap_vals_row: np.ndarray,
    feature_names: list[str],
    pd_value: float,
    top_n: int = 3,
) -> str:
    pairs = sorted(zip(shap_vals_row, feature_names), key=lambda x: abs(x[0]), reverse=True)
    top = pairs[:top_n]

    risk_label = "High risk" if pd_value >= 0.15 else "Low risk"
    reasons = []
    for val, feat in top:
        clean_name = feat.replace("_", " ").replace("num ", "").strip()
        reasons.append(f"{'high' if val > 0 else 'low'} {clean_name}")

    reasons_str = ", ".join(reasons[:-1]) + f", and {reasons[-1]}" if len(reasons) > 1 else reasons[0]
    return f"{risk_label} (PD={pd_value:.1%}): primarily driven by {reasons_str}."
