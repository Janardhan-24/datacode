"""Exportable markdown reporting for the AutoML copilot."""

from __future__ import annotations

import pandas as pd


def _df_to_markdown(df: pd.DataFrame, max_rows: int = 12) -> str:
    if df is None or df.empty:
        return "No data available."
    preview = df.head(max_rows).copy()
    columns = [str(column) for column in preview.columns]
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = []
    for _, row in preview.iterrows():
        values = [str(row[column]).replace("|", "/") for column in preview.columns]
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join([header, separator] + rows)


def build_markdown_report(analysis: dict) -> str:
    """Build a hackathon-ready markdown report from the current analysis state."""
    profile = analysis["profile"]
    problem = analysis["problem_info"]
    training = analysis["training_summary"]
    workflow = analysis["workflow"]

    sections = [
        "# AutoML Data Science Copilot Report",
        "## Executive Summary",
        f"- Dataset health: {profile['health_score']}/100 ({profile['health_grade']})",
        f"- Rows: {profile['rows']}",
        f"- Columns: {profile['columns']}",
        f"- Workflow: {problem['problem_type'].replace('_', ' ').title()}",
        f"- Reason: {problem['reason']}",
        f"- Best model: {training.get('best_model_name', 'Not trained')}",
        "## Workflow",
        _df_to_markdown(workflow),
        "## Model Results",
        _df_to_markdown(training.get("results")),
        "## Feature Importance",
        _df_to_markdown(training.get("feature_importance")),
        "## AI Explanation",
        analysis.get("explanation", "No explanation generated."),
        "## Data Quality Findings",
    ]
    sections.extend([f"- {finding}" for finding in profile.get("health_findings", [])])

    if training.get("artifact_path"):
        sections.extend(["## Model Artifact", f"- Saved at `{training['artifact_path']}`"])

    return "\n\n".join(sections)
