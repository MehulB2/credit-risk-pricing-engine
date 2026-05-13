"""
Train and compare Logistic Regression vs LightGBM for probability of default.

Usage:
    python -m src.model_training
    python -m src.model_training --data path/to/loans.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from loguru import logger
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

try:
    import lightgbm as lgb
    _LGBM_AVAILABLE = True
except ImportError:
    _LGBM_AVAILABLE = False
    logger.warning("LightGBM not installed — training Logistic Regression only.")

from src.config import METRICS_PATH, MODEL_PATH, PLOTS_DIR, TARGET_COL
from src.data_loader import clean_data, load_data, split_data
from src.feature_engineering import build_pipeline, engineer_features, get_feature_columns
from src.utils import ensure_output_dir, save_model, setup_logger


def _build_candidate_models() -> dict[str, object]:
    models: dict[str, object] = {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced",
            solver="lbfgs",
            max_iter=1_000,
            random_state=42,
        )
    }
    if _LGBM_AVAILABLE:
        models["LightGBM"] = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
            feature_name="auto",
        )
    return models


def _evaluate_pipeline(pipeline: object, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred),
    }


def _cv_auc(pipeline: object, X: pd.DataFrame, y: pd.Series, cv: int = 5) -> float:
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=skf, scoring="roc_auc", n_jobs=-1)
    return round(scores.mean(), 4)


def _plot_roc(results: dict, X_test, y_test, pipelines: dict, out_dir: Path):
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#2563eb", "#dc2626", "#16a34a", "#d97706"]
    for (name, metrics), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, pipelines[name].predict_proba(X_test)[:, 1])
        ax.plot(fpr, tpr, label=f"{name}  (AUC={metrics['roc_auc']:.3f})", color=color, lw=2)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve")
    ax.legend(loc="lower right")
    sns.despine()
    fig.savefig(out_dir / "roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_calibration(results: dict, X_test, y_test, pipelines: dict, out_dir: Path):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    for (name, _), color in zip(results.items(), ["#2563eb", "#dc2626"]):
        frac, mean_pred = calibration_curve(y_test, pipelines[name].predict_proba(X_test)[:, 1], n_bins=10)
        ax.plot(mean_pred, frac, marker="o", label=name, color=color, lw=2)
    ax.set(xlabel="Mean Predicted Probability", ylabel="Fraction of Positives",
           title="Calibration Curve")
    ax.legend()
    sns.despine()
    fig.savefig(out_dir / "calibration_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion(pipeline: object, name: str, X_test, y_test, out_dir: Path):
    cm = confusion_matrix(y_test, pipeline.predict(X_test))
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Repaid", "Default"], yticklabels=["Repaid", "Default"])
    ax.set(xlabel="Predicted", ylabel="Actual", title=f"Confusion Matrix — {name}")
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict:
    plots_dir = ensure_output_dir(PLOTS_DIR)

    df_eng = engineer_features(df)
    X_train, X_test, y_train, y_test = split_data(df_eng, target_col, test_size, random_state)
    numeric_cols, categorical_cols = get_feature_columns(df_eng, target_col)

    candidate_models = _build_candidate_models()
    fitted_pipelines: dict[str, object] = {}
    results: dict[str, dict] = {}

    logger.info("--- Cross-validation (5-fold, AUC) ---")
    for name, estimator in candidate_models.items():
        pipeline = build_pipeline(estimator, numeric_cols, categorical_cols)
        cv_auc = _cv_auc(pipeline, X_train, y_train)
        logger.info(f"  {name:<22} CV AUC = {cv_auc:.4f}")
        pipeline.fit(X_train, y_train)
        metrics = _evaluate_pipeline(pipeline, X_test, y_test)
        metrics["cv_auc_mean"] = cv_auc
        fitted_pipelines[name] = pipeline
        results[name] = metrics

    logger.info("--- Test-set metrics ---")
    for name, m in results.items():
        logger.info(f"  {name:<22} AUC={m['roc_auc']:.4f}  P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}")

    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_pipeline = fitted_pipelines[best_name]
    logger.info(f"Best model: {best_name}  (AUC={results[best_name]['roc_auc']:.4f})")

    # CalibratedClassifierCV with cv='prefit' was removed in sklearn 1.4, so we
    # rebuild a fresh pipeline and let it handle internal splitting.
    fresh_pipeline = build_pipeline(clone(candidate_models[best_name]), numeric_cols, categorical_cols)
    calibrated = CalibratedClassifierCV(fresh_pipeline, cv=5, method="isotonic")
    calibrated.fit(X_train, y_train)
    cal_auc = roc_auc_score(y_test, calibrated.predict_proba(X_test)[:, 1])
    logger.info(f"Calibrated {best_name} AUC = {cal_auc:.4f}")
    results[best_name]["calibrated_auc"] = round(cal_auc, 4)

    _plot_roc(results, X_test, y_test, fitted_pipelines, plots_dir)
    _plot_calibration(results, X_test, y_test, fitted_pipelines, plots_dir)
    _plot_confusion(best_pipeline, best_name, X_test, y_test, plots_dir)

    save_model(calibrated, MODEL_PATH)

    metrics_out = {"best_model": best_name, "models": results}
    ensure_output_dir("outputs")
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_out, f, indent=2)
    logger.info(f"Metrics saved → {METRICS_PATH}")

    logger.info(classification_report(y_test, best_pipeline.predict(X_test),
                                      target_names=["Repaid", "Default"]))

    return {"best_model_name": best_name, "metrics": metrics_out, "best_pipeline": calibrated}


def main() -> None:
    setup_logger()
    parser = argparse.ArgumentParser(description="Train Credit Risk PD models")
    parser.add_argument("--data", default=None, help="Path to loan CSV (default: bundled sample)")
    args = parser.parse_args()
    train_and_evaluate(clean_data(load_data(args.data)))


if __name__ == "__main__":
    main()
