"""Adaptive task detection and model recommendations."""

from __future__ import annotations

import pandas as pd

from data_profiler import detect_recommendation_columns


SUPPORTED_TASKS = [
    "auto",
    "classification",
    "regression",
    "clustering",
    "time_series",
    "nlp",
    "recommendation",
]


def _forced_task_response(task: str) -> dict:
    return {
        "problem_type": task,
        "confidence": 1.0,
        "reason": f"You selected the {task.replace('_', ' ')} workflow.",
        "signals": ["manual override"],
    }


def detect_problem_type(
    df: pd.DataFrame,
    target_column: str | None = None,
    selected_task: str = "auto",
    time_column: str | None = None,
    text_column: str | None = None,
) -> dict:
    """Detect the most suitable workflow for the uploaded dataset."""
    selected_task = selected_task or "auto"
    if selected_task not in SUPPORTED_TASKS:
        raise ValueError(f"Unsupported task '{selected_task}'.")
    if selected_task != "auto":
        return _forced_task_response(selected_task)

    if not target_column:
        return {
            "problem_type": "clustering",
            "confidence": 0.86,
            "reason": "No target column was provided, so the safest workflow is to group similar rows.",
            "signals": ["no target column", "unsupervised analysis"],
        }

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' was not found in the dataset.")

    target = df[target_column].dropna()
    unique_count = int(target.nunique())
    row_count = int(len(target))
    signals = []

    if time_column:
        signals.append(f"time column: {time_column}")
        if pd.api.types.is_numeric_dtype(target):
            return {
                "problem_type": "time_series",
                "confidence": 0.92,
                "reason": "A time column and numeric target are available, so forecasting is appropriate.",
                "signals": signals,
            }

    if text_column:
        signals.append(f"text column: {text_column}")
        if unique_count <= max(30, row_count * 0.2):
            return {
                "problem_type": "nlp",
                "confidence": 0.9,
                "reason": "A free-text column and category-like target are available, so text classification fits.",
                "signals": signals,
            }

    rec_columns = detect_recommendation_columns(df)
    if rec_columns.get("user") and rec_columns.get("item") and rec_columns.get("rating") == target_column:
        return {
            "problem_type": "recommendation",
            "confidence": 0.88,
            "reason": "The data looks like user-item-rating feedback, so a recommender workflow fits.",
            "signals": [f"{key}: {value}" for key, value in rec_columns.items() if value],
        }

    if unique_count <= 1:
        return {
            "problem_type": "classification",
            "confidence": 0.55,
            "reason": "The target has only one visible class; more examples are needed before training is reliable.",
            "signals": ["single target class"],
        }

    if pd.api.types.is_numeric_dtype(target):
        unique_ratio = unique_count / max(row_count, 1)
        signals.extend([f"numeric target", f"unique ratio {unique_ratio:.2f}"])
        if unique_count > 15 and unique_ratio > 0.08:
            return {
                "problem_type": "regression",
                "confidence": 0.9,
                "reason": "The target is numeric with many possible values, so the workflow should predict a number.",
                "signals": signals,
            }

    return {
        "problem_type": "classification",
        "confidence": 0.88,
        "reason": "The target has a limited set of repeated values, so the workflow should predict a category.",
        "signals": signals or ["category-like target"],
    }


def suggest_models(problem_type: str) -> list[dict]:
    """Return practical model recommendations with judge-friendly tradeoffs."""
    recommendations = {
        "classification": [
            {
                "model": "Logistic Regression",
                "why": "Fast, transparent baseline for category prediction.",
                "advantages": "Easy to explain and works well on clean, linearly separable data.",
                "limitations": "May miss curved patterns or complex feature interactions.",
                "expected_performance": "Strong baseline; best when signal is direct.",
            },
            {
                "model": "Random Forest Classifier",
                "why": "Robust model for mixed numeric and categorical datasets.",
                "advantages": "Handles non-linear patterns and exposes feature importance.",
                "limitations": "Less transparent than a linear model and can overfit small data.",
                "expected_performance": "Often competitive on hackathon tabular datasets.",
            },
            {
                "model": "Gradient Boosting Classifier",
                "why": "Sequential trees can capture subtle patterns.",
                "advantages": "Strong predictive performance on structured data.",
                "limitations": "More sensitive to noisy labels and tuning choices.",
                "expected_performance": "High upside when enough rows are available.",
            },
        ],
        "regression": [
            {
                "model": "Linear Regression",
                "why": "Transparent baseline for numeric prediction.",
                "advantages": "Fast, interpretable, and useful for spotting directional relationships.",
                "limitations": "Assumes mostly straight-line relationships.",
                "expected_performance": "Reliable baseline; strongest on steady trends.",
            },
            {
                "model": "Random Forest Regressor",
                "why": "Captures non-linear behavior without heavy tuning.",
                "advantages": "Works well with mixed features and outliers.",
                "limitations": "Forecasts can be less smooth and less extrapolative.",
                "expected_performance": "Strong default for tabular numeric targets.",
            },
            {
                "model": "Gradient Boosting Regressor",
                "why": "Optimizes residual errors step by step.",
                "advantages": "Often improves over a single forest on structured data.",
                "limitations": "Can overfit if data is very small or noisy.",
                "expected_performance": "High upside after validation.",
            },
        ],
        "clustering": [
            {
                "model": "K-Means Clustering",
                "why": "Groups rows by similarity when no target exists.",
                "advantages": "Fast, simple, and gives interpretable segments.",
                "limitations": "Works best when clusters are compact and numeric features are meaningful.",
                "expected_performance": "Useful first segmentation baseline measured by silhouette score.",
            },
            {
                "model": "Cluster Profiling",
                "why": "Explains what makes each segment different.",
                "advantages": "Converts unsupervised labels into business-readable insights.",
                "limitations": "Requires human review before operational use.",
                "expected_performance": "Best for dashboard storytelling and exploration.",
            },
        ],
        "time_series": [
            {
                "model": "Lagged Linear Regression",
                "why": "Uses recent historical values and calendar signals.",
                "advantages": "Transparent and fast for baseline forecasting.",
                "limitations": "Cannot learn highly irregular seasonal behavior without more features.",
                "expected_performance": "Good first forecast when the series is stable.",
            },
            {
                "model": "Random Forest Forecaster",
                "why": "Learns non-linear relationships between lags and future values.",
                "advantages": "Handles changing patterns better than a simple line.",
                "limitations": "Less reliable for extrapolating far outside observed values.",
                "expected_performance": "Competitive short-horizon forecast baseline.",
            },
        ],
        "nlp": [
            {
                "model": "TF-IDF Logistic Regression",
                "why": "Turns text into weighted words and predicts the label.",
                "advantages": "Fast, explainable, and strong on small text classification tasks.",
                "limitations": "Does not understand deep context like a transformer model.",
                "expected_performance": "Excellent lightweight baseline for hackathon demos.",
            },
            {
                "model": "TF-IDF Random Forest",
                "why": "Adds non-linear modeling on text features.",
                "advantages": "Can catch word combinations a linear model may miss.",
                "limitations": "Can be slower and less stable on sparse text.",
                "expected_performance": "Useful comparison model.",
            },
        ],
        "recommendation": [
            {
                "model": "User-Item Baseline Recommender",
                "why": "Combines user taste, item popularity, and global rating patterns.",
                "advantages": "Fast, explainable, and works without deep learning infrastructure.",
                "limitations": "Cold-start users and items need fallback recommendations.",
                "expected_performance": "Strong baseline for ratings-style recommendation data.",
            },
            {
                "model": "Popularity Recommender",
                "why": "Shows the safest items when personalization data is sparse.",
                "advantages": "Very robust and easy to explain.",
                "limitations": "Not deeply personalized.",
                "expected_performance": "Good fallback for new users.",
            },
        ],
    }

    return recommendations.get(problem_type, recommendations["clustering"])
