"""AI-style workflow builder for each adaptive ML task."""

from __future__ import annotations

import pandas as pd


def build_workflow(profile: dict, problem_info: dict, training_summary: dict) -> pd.DataFrame:
    """Return an executable workflow trace for the current dataset."""
    task = problem_info["problem_type"]
    target = profile.get("target_column") or "not required"
    steps = [
        ("Ingest CSV", "complete", f"Loaded {profile['rows']} rows and {profile['columns']} columns."),
        ("Profile schema", "complete", "Detected numeric, categorical, text, datetime, and identifier columns."),
        ("Assess data health", "complete", f"Health score is {profile['health_score']}/100."),
        ("Infer workflow", "complete", f"Selected {task.replace('_', ' ')} with confidence {problem_info.get('confidence', 0):.0%}."),
        ("Set target", "complete" if profile.get("target_column") else "skipped", f"Target column: {target}."),
    ]

    if task == "clustering":
        steps.extend(
            [
                ("Preprocess features", "complete", "Filled gaps, encoded categories, and scaled features."),
                ("Train clusters", "complete" if training_summary.get("status") == "trained" else "needs attention", "Segmented similar rows with K-Means."),
                ("Explain segments", "complete", "Generated cluster counts and numeric profiles."),
            ]
        )
    elif task == "time_series":
        steps.extend(
            [
                ("Order by time", "complete", f"Using time column {training_summary.get('time_column', 'selected time column')}."),
                ("Create lags", "complete", "Built lag and calendar features."),
                ("Train forecasters", "complete" if training_summary.get("status") == "trained" else "needs attention", "Compared linear and random forest forecasters."),
                ("Score forecast", "complete", "Reported RMSE and MAPE."),
            ]
        )
    elif task == "nlp":
        steps.extend(
            [
                ("Vectorize text", "complete", "Converted text into TF-IDF word signals."),
                ("Train text classifiers", "complete" if training_summary.get("status") == "trained" else "needs attention", "Compared lightweight text classifiers."),
                ("Explain words", "complete", "Surfaced the highest-weighted text signals."),
            ]
        )
    elif task == "recommendation":
        steps.extend(
            [
                ("Map feedback", "complete", "Detected user, item, and rating columns."),
                ("Train recommender", "complete" if training_summary.get("status") == "trained" else "needs attention", "Built user-item baseline predictions."),
                ("Rank items", "complete", "Generated top item recommendations."),
            ]
        )
    else:
        steps.extend(
            [
                ("Preprocess features", "complete", "Filled gaps, encoded categories, scaled numeric columns."),
                ("Split data", "complete", "Separated train and test rows."),
                ("Train models", "complete" if training_summary.get("status") == "trained" else "needs attention", "Compared multiple candidate models."),
                ("Evaluate winner", "complete", "Reported task-specific metrics and explainability."),
            ]
        )

    steps.append(("Generate report", "complete", "Prepared AI summary and downloadable markdown report."))
    return pd.DataFrame(steps, columns=["step", "status", "detail"])
