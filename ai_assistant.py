"""Deterministic local assistant for data-science Q&A inside the dashboard."""

from __future__ import annotations

import pandas as pd


def _metric_sentence(training_summary: dict) -> str:
    if training_summary.get("status") != "trained":
        return training_summary.get("message", "No trained model is available yet.")

    model = training_summary.get("best_model_name", "the best model")
    metrics = training_summary.get("best_metrics", {})
    metric_text = ", ".join([f"{key}: {value}" for key, value in metrics.items() if value is not None])
    return f"{model} is currently leading. Best metrics: {metric_text}."


def _top_features(training_summary: dict) -> str:
    importance = training_summary.get("feature_importance")
    if importance is None or importance.empty:
        return "Feature importance is not available for this workflow."
    top = importance.head(5)
    return "Most influential signals: " + ", ".join(top["feature"].astype(str).tolist()) + "."


def _missing_answer(profile: dict) -> str:
    missing = profile.get("missing_summary", pd.DataFrame())
    if missing.empty or missing["missing_values"].sum() == 0:
        return "No missing values were detected."
    top = missing.sort_values("missing_values", ascending=False).head(5)
    parts = [f"{row.column}: {int(row.missing_values)}" for row in top.itertuples()]
    return "Missing values by column: " + ", ".join(parts) + "."


def _expertise_suffix(expertise: str) -> str:
    if expertise == "Expert":
        return "For production, validate with cross-validation, leakage checks, calibration, and monitoring."
    if expertise == "Practitioner":
        return "Next practical step: inspect errors and compare this against a simple baseline."
    return "Plain-English takeaway: use the result as a first guide, then test it on fresh data."


def answer_dataset_question(
    question: str,
    profile: dict,
    problem_info: dict,
    training_summary: dict,
    expertise: str = "Beginner",
) -> str:
    """Answer common data-science questions without sending data to an external service."""
    question = (question or "").strip()
    if not question:
        return "Ask about missing values, model choice, metrics, features, dataset health, outliers, or next steps."

    q = question.lower()
    answer = ""

    if any(token in q for token in ("missing", "null", "nan", "empty")):
        answer = _missing_answer(profile)
    elif any(token in q for token in ("best model", "model choice", "selected", "winner", "recommend")):
        answer = (
            f"The selected workflow is {problem_info['problem_type'].replace('_', ' ')} because "
            f"{problem_info['reason'].lower()} {_metric_sentence(training_summary)}"
        )
    elif any(token in q for token in ("metric", "score", "accuracy", "rmse", "auc", "f1", "mae")):
        answer = _metric_sentence(training_summary)
    elif any(token in q for token in ("feature", "important", "signal", "column")):
        answer = _top_features(training_summary)
    elif any(token in q for token in ("health", "quality", "risk")):
        findings = " ".join(profile.get("health_findings", []))
        answer = f"Dataset health is {profile['health_score']}/100 ({profile['health_grade']}). {findings}"
    elif any(token in q for token in ("outlier", "anomaly")):
        outliers = profile.get("outlier_summary", pd.DataFrame())
        if outliers.empty or outliers["outliers"].sum() == 0:
            answer = "No strong numeric outlier pattern was detected."
        else:
            top = outliers.head(3)
            answer = "Largest outlier signals: " + ", ".join(
                [f"{row.column} ({row.outlier_percent}%)" for row in top.itertuples()]
            ) + "."
    elif any(token in q for token in ("next", "improve", "production", "deploy")):
        answer = (
            "Recommended next steps: validate on more data, review data leakage, tune the top model, "
            "save the model artifact, and monitor data drift after deployment."
        )
    else:
        answer = (
            f"This dataset has {profile['rows']} rows, {profile['columns']} columns, and a "
            f"{problem_info['problem_type'].replace('_', ' ')} workflow. {_metric_sentence(training_summary)}"
        )

    return f"{answer} {_expertise_suffix(expertise)}"
