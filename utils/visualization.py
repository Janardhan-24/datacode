"""Matplotlib and seaborn visualizations for the Streamlit dashboard."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid")


def _empty_figure(message: str):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=12)
    ax.set_axis_off()
    fig.tight_layout()
    return fig


def correlation_heatmap(df: pd.DataFrame):
    """Build a correlation heatmap for numeric columns."""
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] < 2:
        return _empty_figure("At least two numeric columns are needed for a correlation heatmap.")

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(
        numeric_df.corr(numeric_only=True),
        annot=True,
        fmt=".2f",
        cmap="crest",
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Numeric Column Correlations")
    fig.tight_layout()
    return fig


def distribution_plots(df: pd.DataFrame, columns=None, max_plots: int = 4):
    """Build distribution plots for selected numeric columns."""
    numeric_columns = columns or df.select_dtypes(include="number").columns.tolist()
    numeric_columns = numeric_columns[:max_plots]

    if not numeric_columns:
        return _empty_figure("No numeric columns are available for distribution plots.")

    fig, axes = plt.subplots(len(numeric_columns), 1, figsize=(8, 3 * len(numeric_columns)))
    if len(numeric_columns) == 1:
        axes = [axes]

    palette = ["#1f77b4", "#2ca02c", "#9467bd", "#d62728"]
    for index, (ax, column) in enumerate(zip(axes, numeric_columns)):
        sns.histplot(df[column].dropna(), kde=True, ax=ax, color=palette[index % len(palette)])
        ax.set_title(f"Distribution of {column}")
        ax.set_xlabel(column)

    fig.tight_layout()
    return fig


def missingness_plot(missing_summary: pd.DataFrame):
    """Build a missingness bar chart."""
    if missing_summary is None or missing_summary.empty or missing_summary["missing_values"].sum() == 0:
        return _empty_figure("No missing values detected.")

    plot_df = missing_summary.sort_values("missing_percent", ascending=True).tail(12)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=plot_df, x="missing_percent", y="column", ax=ax, color="#e07a5f")
    ax.set_title("Missing Values by Column")
    ax.set_xlabel("Missing percent")
    ax.set_ylabel("")
    fig.tight_layout()
    return fig


def outlier_plot(outlier_summary: pd.DataFrame):
    """Build an outlier bar chart."""
    if outlier_summary is None or outlier_summary.empty or outlier_summary["outliers"].sum() == 0:
        return _empty_figure("No notable numeric outliers detected.")

    plot_df = outlier_summary.sort_values("outlier_percent", ascending=True).tail(12)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=plot_df, x="outlier_percent", y="column", ax=ax, color="#f2cc8f")
    ax.set_title("Outlier Rate by Numeric Column")
    ax.set_xlabel("Outlier percent")
    ax.set_ylabel("")
    fig.tight_layout()
    return fig


def feature_importance_plot(feature_importance: pd.DataFrame):
    """Build a horizontal feature importance chart."""
    if feature_importance is None or feature_importance.empty:
        return _empty_figure("Feature importance will appear after a model exposes importance values.")

    plot_df = feature_importance.sort_values("importance", ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=plot_df, x="importance", y="feature", ax=ax, color="#3d5a80")
    ax.set_title("Most Useful Signals")
    ax.set_xlabel("Importance")
    ax.set_ylabel("")
    fig.tight_layout()
    return fig


def confusion_matrix_plot(confusion_matrix_df: pd.DataFrame):
    """Build a confusion matrix heatmap."""
    if confusion_matrix_df is None or confusion_matrix_df.empty:
        return _empty_figure("Confusion matrix appears for classification workflows.")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(confusion_matrix_df, annot=True, fmt="g", cmap="mako", ax=ax)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    return fig


def cluster_count_plot(cluster_counts: pd.DataFrame):
    """Build a cluster size plot."""
    if cluster_counts is None or cluster_counts.empty:
        return _empty_figure("Cluster counts appear after clustering.")

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=cluster_counts, x="cluster", y="rows", ax=ax, color="#81b29a")
    ax.set_title("Rows per Cluster")
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Rows")
    fig.tight_layout()
    return fig


def forecast_plot(forecast: pd.DataFrame):
    """Build actual vs predicted forecast chart."""
    if forecast is None or forecast.empty:
        return _empty_figure("Forecast results appear for time-series workflows.")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(forecast["time"], forecast["actual"], marker="o", label="Actual", color="#1f77b4")
    ax.plot(forecast["time"], forecast["predicted"], marker="o", label="Predicted", color="#d62728")
    ax.set_title("Forecast: Actual vs Predicted")
    ax.set_xlabel("Time")
    ax.set_ylabel("Value")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    fig.tight_layout()
    return fig


def recommendation_plot(top_recommendations: pd.DataFrame):
    """Build top item recommendation chart."""
    if top_recommendations is None or top_recommendations.empty:
        return _empty_figure("Recommendations appear for user-item-rating datasets.")

    item_column = top_recommendations.columns[0]
    plot_df = top_recommendations.sort_values("average_rating", ascending=True).tail(10)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=plot_df, x="average_rating", y=item_column, ax=ax, color="#9d4edd")
    ax.set_title("Top Recommended Items")
    ax.set_xlabel("Average Rating")
    ax.set_ylabel("")
    fig.tight_layout()
    return fig
