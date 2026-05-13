"""
Credit Risk & Loan Pricing Engine — Streamlit Dashboard

Tabs:
    1. Portfolio View  — upload data, see predictions & KPI cards
    2. Model Insights  — ROC, calibration, confusion matrix, feature importance
    3. SHAP Explorer   — global summary + per-applicant waterfall + plain-English explanation
    4. Export          — download scored results as CSV

Run:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import io
import os
import sys
import json
from pathlib import Path

# Allow imports from project root when running via `streamlit run app/streamlit_app.py`
ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    BASE_RATE,
    DECISION_THRESHOLDS,
    FUNDING_COST,
    LGD,
    METRICS_PATH,
    MODEL_PATH,
    SAMPLE_DATA_PATH,
)
from src.data_loader import clean_data, validate_columns
from src.explainability import compute_shap_values, explain_borrower, feature_importance
from src.feature_engineering import engineer_features
from src.pricing_engine import score_portfolio
from src.utils import load_model


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Credit Risk & Loan Pricing Engine",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Sidebar — configurable assumptions
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("Model Parameters")
    st.markdown("Adjust financial assumptions in real time.")

    lgd = st.slider("Loss Given Default (LGD)", 0.10, 0.90, LGD, 0.05,
                    help="Fraction of loan lost if a borrower defaults. Industry default: 45%.")
    base_rate = st.slider("Base Rate", 0.00, 0.10, BASE_RATE, 0.005,
                          format="%.3f",
                          help="Risk-free rate (e.g. central bank policy rate).")
    funding_cost = st.slider("Funding Cost", 0.00, 0.05, FUNDING_COST, 0.005,
                             format="%.3f",
                             help="Spread to cover the bank's cost of wholesale funding.")

    approve_thresh = st.slider(
        "Approve threshold (PD <)", 0.05, 0.30,
        DECISION_THRESHOLDS["Approve"], 0.01, format="%.2f",
    )
    review_thresh = st.slider(
        "Review threshold (PD <)", approve_thresh + 0.01, 0.60,
        DECISION_THRESHOLDS["Review"], 0.01, format="%.2f",
    )

    st.divider()
    st.caption("Model: Credit Risk & Loan Pricing Engine v1.0 by Mehul Bisht")


# ---------------------------------------------------------------------------
# Load model (cached)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading model...")
def _load_model_cached() -> object:
    return load_model(MODEL_PATH)


def _get_fitted_base_pipeline(model: object) -> object:
    """Extract a fitted base pipeline from a CalibratedClassifierCV (cv=5) model.

    When fitted with cv=5, model.estimator is the *unfitted* template.
    The actual fitted pipelines are in model.calibrated_classifiers_[i].estimator.
    """
    if hasattr(model, "calibrated_classifiers_"):
        return model.calibrated_classifiers_[0].estimator
    return model


@st.cache_data(show_spinner="Scoring portfolio...")
def _score_df(df_bytes: bytes, lgd: float, base_rate: float, funding_cost: float) -> pd.DataFrame:
    """Score the portfolio. Decision thresholds are applied outside this function
    so slider changes take effect immediately without re-running the model."""
    df = pd.read_csv(io.BytesIO(df_bytes))
    df = clean_data(df)
    df_eng = engineer_features(df)
    model = _load_model_cached()
    return score_portfolio(df_eng, model, lgd=lgd, base_rate=base_rate, funding_cost=funding_cost)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("🏦 Credit Risk & Loan Pricing Engine")
st.markdown(
    "Probability-of-default scoring, expected loss calculations, "
    "risk-adjusted pricing, and SHAP-powered explanations across a portfolio of 5,000 synthetic loans."
)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

sample_path = ROOT / SAMPLE_DATA_PATH
with open(sample_path, "rb") as f:
    raw_bytes = f.read()

# Check model exists
if not Path(MODEL_PATH).exists():
    st.error(
        "No trained model found. Run `python -m src.model_training` first, "
        "then restart the dashboard."
    )
    st.stop()

try:
    scored_df = _score_df(raw_bytes, lgd, base_rate, funding_cost).copy()
    # Apply decision thresholds live — outside the cache so slider changes take effect instantly
    scored_df["decision"] = scored_df["pd"].apply(
        lambda p: "Approve" if p < approve_thresh else ("Review" if p < review_thresh else "Reject")
    )
except Exception as e:
    st.error(f"Scoring failed: {e}")
    st.stop()


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs(
    ["📋 Portfolio View", "📈 Model Insights", "🔍 SHAP Explorer", "💾 Export"]
)


# ── Tab 1: Portfolio View ────────────────────────────────────────────────────

with tab1:
    st.subheader("Portfolio Summary")

    total_loans = len(scored_df)
    avg_pd = scored_df["pd"].mean()
    total_el = scored_df["expected_loss"].sum()
    pct_approved = (scored_df["decision"] == "Approve").mean()
    pct_review = (scored_df["decision"] == "Review").mean()
    pct_rejected = (scored_df["decision"] == "Reject").mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Loans", f"{total_loans:,}")
    c2.metric("Avg Probability of Default", f"{avg_pd:.1%}")
    c3.metric("Total Expected Loss", f"${total_el:,.0f}")
    c4.metric("Approval Rate", f"{pct_approved:.1%}")

    c5, c6 = st.columns(2)
    with c5:
        band_counts = scored_df["risk_band"].value_counts()
        fig, ax = plt.subplots(figsize=(5, 3))
        colors_map = {"Low": "#16a34a", "Medium": "#d97706", "High": "#dc2626", "Very High": "#7c3aed"}
        band_order = ["Low", "Medium", "High", "Very High"]
        vals = [band_counts.get(b, 0) for b in band_order]
        clrs = [colors_map[b] for b in band_order]
        ax.bar(band_order, vals, color=clrs)
        ax.set(title="Borrowers by Risk Band", ylabel="Count")
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with c6:
        decision_counts = scored_df["decision"].value_counts()
        fig2, ax2 = plt.subplots(figsize=(4, 3))
        dec_colors = {"Approve": "#16a34a", "Review": "#d97706", "Reject": "#dc2626"}
        ax2.pie(
            [decision_counts.get(d, 0) for d in ["Approve", "Review", "Reject"]],
            labels=["Approve", "Review", "Reject"],
            colors=[dec_colors[d] for d in ["Approve", "Review", "Reject"]],
            autopct="%1.1f%%",
            startangle=90,
        )
        ax2.set_title("Decision Breakdown")
        st.pyplot(fig2, use_container_width=True)
        plt.close(fig2)

    st.subheader("Loan Predictions")
    display_cols = [
        c for c in [
            "loan_id", "loan_amount", "annual_income", "pd", "expected_loss",
            "risk_band", "recommended_rate", "decision",
        ]
        if c in scored_df.columns
    ]

    def _colour_decision(val: str) -> str:
        return {
            "Approve": "color: #16a34a; font-weight: bold",
            "Review": "color: #d97706; font-weight: bold",
            "Reject": "color: #dc2626; font-weight: bold",
        }.get(val, "")

    def _colour_band(val: str) -> str:
        return {
            "Low": "color: #16a34a",
            "Medium": "color: #d97706",
            "High": "color: #dc2626",
            "Very High": "color: #7c3aed; font-weight: bold",
        }.get(val, "")

    styled = (
        scored_df[display_cols]
        .style.format({
            "pd": "{:.1%}",
            "expected_loss": "${:,.0f}",
            "recommended_rate": "{:.2%}",
            "loan_amount": "${:,.0f}",
            "annual_income": "${:,.0f}",
        })
        .map(_colour_decision, subset=["decision"])
        .map(_colour_band, subset=["risk_band"])
    )
    st.dataframe(styled, use_container_width=True, height=400)


# ── Tab 2: Model Insights ────────────────────────────────────────────────────

with tab2:
    plots_dir = ROOT / "outputs" / "plots"

    col1, col2 = st.columns(2)
    with col1:
        roc_path = plots_dir / "roc_curve.png"
        if roc_path.exists():
            st.image(str(roc_path), caption="ROC Curve", use_container_width=True)
        else:
            st.info("Train the model to generate the ROC curve.")
    with col2:
        cal_path = plots_dir / "calibration_curve.png"
        if cal_path.exists():
            st.image(str(cal_path), caption="Calibration Curve", use_container_width=True)
        else:
            st.info("Train the model to generate the calibration curve.")

    cm_path = plots_dir / "confusion_matrix.png"
    if cm_path.exists():
        st.image(str(cm_path), caption="Confusion Matrix (Best Model)", use_container_width=False)

    st.subheader("Model Metrics")
    metrics_path = ROOT / METRICS_PATH
    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics_data = json.load(f)
        best_name = metrics_data.get("best_model", "")
        rows = []
        for name, m in metrics_data.get("models", {}).items():
            rows.append({
                "Model": f"{'★ ' if name == best_name else ''}{name}",
                "CV AUC": m.get("cv_auc_mean", "—"),
                "Test AUC": m.get("roc_auc", "—"),
                "Precision": m.get("precision", "—"),
                "Recall": m.get("recall", "—"),
                "F1": m.get("f1", "—"),
            })
        st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)
    else:
        st.info("No metrics file found. Train the model first.")

    st.subheader("Feature Importance")
    try:
        model = _load_model_cached()
        base_pipeline = _get_fitted_base_pipeline(model)
        fi_df = feature_importance(base_pipeline)
        top_fi = fi_df.head(15)
        fig3, ax3 = plt.subplots(figsize=(8, 5))
        ax3.barh(top_fi["feature"][::-1], top_fi["importance_pct"][::-1], color="#2563eb")
        ax3.set(xlabel="Relative Importance", title="Top 15 Features")
        ax3.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig3, use_container_width=True)
        plt.close(fig3)
    except Exception as e:
        st.warning(f"Feature importance unavailable: {e}")


# ── Tab 3: SHAP Explorer ─────────────────────────────────────────────────────

with tab3:
    st.subheader("SHAP Global Summary")
    st.caption("Based on a sample of up to 500 borrowers from the uploaded portfolio.")

    try:
        import shap

        model = _load_model_cached()
        base_pipeline = _get_fitted_base_pipeline(model)
        preprocessor = base_pipeline.named_steps["preprocessor"]

        # Prepare feature matrix (drop target + id columns)
        X_display = scored_df.drop(
            columns=["default", "pd", "expected_loss", "el_margin", "risk_band",
                     "risk_premium", "recommended_rate", "decision", "loan_id"],
            errors="ignore",
        )
        X_sample = X_display.sample(min(300, len(X_display)), random_state=42)
        X_transformed = preprocessor.transform(X_sample)

        # Get feature names from preprocessor
        from src.explainability import _get_feature_names
        feature_names = _get_feature_names(base_pipeline)

        inner_model = base_pipeline.named_steps["model"]
        explainer = shap.Explainer(inner_model, X_transformed)
        shap_vals = explainer(X_transformed)

        fig_shap, ax_shap = plt.subplots(figsize=(9, 6))
        shap.summary_plot(
            shap_vals.values,
            X_transformed,
            feature_names=feature_names,
            plot_type="dot",
            show=False,
            max_display=12,
        )
        st.pyplot(fig_shap, use_container_width=True)
        plt.close(fig_shap)

        st.subheader("Individual Applicant Explanation")
        loan_ids = scored_df["loan_id"].tolist() if "loan_id" in scored_df.columns else list(range(len(scored_df)))
        selected = st.selectbox("Select applicant", loan_ids[:min(300, len(loan_ids))])

        idx = loan_ids.index(selected) if selected in loan_ids else 0
        if idx < len(X_sample):
            shap_row = shap_vals.values[idx]
            pd_value = float(scored_df.iloc[idx]["pd"])

            plain_text = explain_borrower(shap_row, feature_names, pd_value)
            band = scored_df.iloc[idx]["risk_band"]
            decision = scored_df.iloc[idx]["decision"]
            rate = scored_df.iloc[idx]["recommended_rate"]

            col_a, col_b, col_c = st.columns(3)
            col_a.metric("PD", f"{pd_value:.1%}")
            col_b.metric("Risk Band", band)
            col_c.metric("Recommended Rate", f"{rate:.2%}")

            st.info(plain_text)

            fig_wf, ax_wf = plt.subplots(figsize=(9, 5))
            shap.waterfall_plot(shap_vals[idx], max_display=10, show=False)
            st.pyplot(fig_wf, use_container_width=True)
            plt.close(fig_wf)
        else:
            st.info("Selected applicant not in SHAP sample — select a lower-index applicant.")

    except ImportError:
        st.warning("SHAP not installed. Run `pip install shap` and restart.")
    except Exception as e:
        st.error(f"SHAP computation failed: {e}")


# ── Tab 4: Export ────────────────────────────────────────────────────────────

with tab4:
    st.subheader("Download Scored Portfolio")
    csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download results as CSV",
        data=csv_bytes,
        file_name="scored_portfolio.csv",
        mime="text/csv",
    )

    st.subheader("Preview")
    st.dataframe(scored_df.head(20), use_container_width=True)

    st.subheader("Column Glossary")
    st.markdown("""
| Column | Description |
|---|---|
| `pd` | Probability of Default — model output calibrated to be a true probability |
| `expected_loss` | EL = PD × LGD × loan_amount — expected $ loss if borrower defaults |
| `el_margin` | EL as a fraction of loan amount — added to interest rate |
| `risk_band` | Low / Medium / High / Very High based on PD thresholds |
| `recommended_rate` | base_rate + funding_cost + el_margin + risk_premium |
| `decision` | Approve (PD < 15%) · Review (15–30%) · Reject (> 30%) |
""")
