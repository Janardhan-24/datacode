"""Plain-language AI-style explanations for the AutoML dashboard."""

from __future__ import annotations

import pandas as pd


def _format_list(values, fallback="none") -> str:
    if not values:
        return fallback
    return ", ".join([str(value) for value in values[:6]])


def _tone(text: str, expertise: str) -> str:
    """Adapt one sentence for the selected audience."""
    if expertise == "Expert":
        return text
    if expertise == "Practitioner":
        return text.replace("holdout rows", "test rows")
    return (
        text.replace("holdout rows", "new rows the model did not see during training")
        .replace("non-linear", "curved or combined")
        .replace("features", "columns")
    )


def _target_pattern(profile: dict) -> str:
    target_summary = profile.get("target_summary")
    if not target_summary:
        return "No target column was selected, so the app focused on grouping rows and understanding the dataset."

    name = target_summary["name"]
    unique_values = target_summary["unique_values"]
    dtype = target_summary["dtype"]

    if target_summary.get("minimum") is not None:
        return (
            f"The target column '{name}' is numeric. Its values range from "
            f"{target_summary['minimum']:.2f} to {target_summary['maximum']:.2f}, "
            f"with an average near {target_summary['mean']:.2f}."
        )

    return f"The target column '{name}' has {unique_values} repeated groups and is stored as {dtype}."


def _strong_numeric_patterns(df: pd.DataFrame, target_column: str | None) -> list:
    if not target_column or target_column not in df.columns:
        return []

    numeric_df = df.select_dtypes(include="number")
    if target_column not in numeric_df.columns or len(numeric_df.columns) < 2:
        return []

    correlations = numeric_df.corr(numeric_only=True)[target_column].drop(labels=[target_column]).dropna()
    if correlations.empty:
        return []

    strongest = correlations.abs().sort_values(ascending=False).head(3)
    return [
        f"'{feature}' moves with the target more than most other numeric columns"
        for feature in strongest.index
    ]


def _model_choice_summary(training_summary: dict, expertise: str) -> str:
    if training_summary.get("status") != "trained":
        return training_summary.get(
            "message",
            "A model was not trained because the selected workflow did not have enough usable information.",
        )

    problem_type = training_summary.get("problem_type")
    best_model = training_summary["best_model_name"]
    metrics = training_summary.get("best_metrics", {})

    if problem_type in {"classification", "nlp"}:
        score = metrics.get("f1_score", metrics.get("accuracy"))
        return _tone(
            f"The best tested model was {best_model}. It was selected because it balanced precision and recall on the holdout rows with an F1 score of {score}.",
            expertise,
        )
    if problem_type in {"regression", "time_series"}:
        return _tone(
            f"The best tested model was {best_model}. It was selected because it produced the lowest RMSE on the holdout rows.",
            expertise,
        )
    if problem_type == "clustering":
        return (
            f"The workflow created {metrics.get('clusters')} clusters with a silhouette score of "
            f"{metrics.get('silhouette_score')}. Higher silhouette values mean the segments are more clearly separated."
        )
    if problem_type == "recommendation":
        return f"The recommender uses user taste, item popularity, and global rating patterns to predict likely ratings."

    return f"The best tested model was {best_model}."


def _limitations(problem_type: str) -> str:
    limitations = {
        "classification": "Main limitation: class imbalance or tiny datasets can make accuracy look better than real-world performance.",
        "regression": "Main limitation: unusual outliers and future values outside the training range may reduce reliability.",
        "clustering": "Main limitation: clusters are exploratory and need human validation before business decisions.",
        "time_series": "Main limitation: this lightweight forecaster is best for short-horizon demos, not long-range production planning.",
        "nlp": "Main limitation: TF-IDF models are fast and explainable, but they do not understand deep language context.",
        "recommendation": "Main limitation: new users and new items still need fallback recommendations until enough behavior is collected.",
    }
    return limitations.get(problem_type, "Main limitation: validate results with domain experts before deployment.")


def generate_ai_explanation(
    profile: dict,
    problem_info: dict,
    recommendations: list,
    training_summary: dict,
    expertise: str = "Beginner",
) -> str:
    """Generate a clear explanation without relying on an external AI service."""
    df = profile["dataframe"]
    problem_type = problem_info["problem_type"]
    target_column = profile.get("target_column")
    numeric = profile.get("numeric_columns", [])
    categorical = profile.get("categorical_columns", [])
    missing_summary = profile.get("missing_summary", pd.DataFrame())
    model_names = [item["model"] for item in recommendations]

    missing_columns = (
        missing_summary.loc[missing_summary["missing_values"] > 0, "column"].astype(str).tolist()
        if not missing_summary.empty
        else []
    )

    lines = [
        f"Dataset health score: {profile['health_score']}/100 ({profile['health_grade']}).",
        f"The dataset has {profile['rows']} rows and {profile['columns']} columns.",
        f"Numeric columns: {_format_list(numeric)}.",
        f"Category or text columns: {_format_list(categorical)}.",
    ]

    if missing_columns:
        lines.append(
            f"Missing values appeared in {_format_list(missing_columns)}. The workflow filled those gaps before modeling."
        )
    else:
        lines.append("No missing values were found, so the first modeling pass could run without imputation risk.")

    lines.append(_target_pattern(profile))
    lines.append(f"Detected workflow: {problem_type.replace('_', ' ')}. Reason: {problem_info['reason']}")

    patterns = _strong_numeric_patterns(df, target_column)
    if patterns:
        lines.append("Strongest visible numeric patterns: " + "; ".join(patterns) + ".")
    else:
        lines.append("No single numeric column dominated the signal, so model comparison matters.")

    if profile.get("imbalance_summary", {}).get("is_imbalanced"):
        lines.append("Class balance warning: " + profile["imbalance_summary"]["message"])

    health_findings = profile.get("health_findings", [])
    if health_findings:
        lines.append("Data quality notes: " + " ".join(health_findings[:3]))

    lines.append(_model_choice_summary(training_summary, expertise))
    lines.append("Recommended models: " + ", ".join(model_names) + ".")
    lines.append(_limitations(problem_type))

    if expertise == "Expert":
        lines.append(
            "Expert note: treat this as a reproducible baseline. Next steps are cross-validation, leakage checks, calibration, and domain-specific feature engineering."
        )
    elif expertise == "Practitioner":
        lines.append(
            "Practitioner note: review the confusion matrix or error metrics before trusting the winner in production."
        )
    else:
        lines.append(
            "Beginner note: the best model is the one that performed best on examples it did not memorize."
        )

    return "\n\n".join(lines)
