"""Dataset loading, validation, and intelligence profiling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from utils.preprocessing import (
    datetime_columns,
    normalize_columns,
    numeric_columns,
    text_columns,
)


MAX_UPLOAD_MB = 100
MAX_PREVIEW_ROWS = 100_000


@dataclass
class UploadValidation:
    """Simple upload validation result."""

    is_valid: bool
    message: str


def validate_uploaded_file(file_or_path, max_size_mb: int = MAX_UPLOAD_MB) -> UploadValidation:
    """Validate a CSV upload before reading it."""
    name = getattr(file_or_path, "name", str(file_or_path))
    if not str(name).lower().endswith(".csv"):
        return UploadValidation(False, "Only CSV files are supported.")

    size = getattr(file_or_path, "size", None)
    if size is not None and size > max_size_mb * 1024 * 1024:
        return UploadValidation(False, f"File is larger than the {max_size_mb} MB limit.")

    return UploadValidation(True, "Upload looks valid.")


def load_dataset(file_or_path) -> pd.DataFrame:
    """Load a CSV dataset from a path or Streamlit uploaded file."""
    validation = validate_uploaded_file(file_or_path)
    if not validation.is_valid:
        raise ValueError(validation.message)

    df = pd.read_csv(file_or_path)
    if df.empty:
        raise ValueError("The CSV file is empty.")
    if df.shape[1] < 1:
        raise ValueError("The CSV file must include at least one column.")
    if len(df) > MAX_PREVIEW_ROWS:
        df = df.head(MAX_PREVIEW_ROWS).copy()

    return normalize_columns(df)


def identify_target_column(df: pd.DataFrame, target_column: str | None) -> str | None:
    """Validate and return the requested target column name."""
    if target_column is None or str(target_column).strip() == "":
        return None

    target_column = str(target_column).strip()
    if target_column not in df.columns:
        available = ", ".join(df.columns.astype(str))
        raise ValueError(f"Target column '{target_column}' was not found. Available columns: {available}")

    return target_column


def detect_numeric_categorical_columns(
    df: pd.DataFrame,
    target_column: str | None = None,
) -> tuple[list, list]:
    """Detect numeric and category-style feature columns."""
    ignored = {target_column} if target_column in df.columns else set()
    dates = set(datetime_columns(df))
    texts = set(text_columns(df))
    numeric = []
    categorical = []

    for column in df.columns:
        if column in ignored:
            continue
        if column in dates or column in texts:
            categorical.append(column)
        elif pd.api.types.is_numeric_dtype(df[column]) and not pd.api.types.is_bool_dtype(df[column]):
            numeric.append(column)
        else:
            categorical.append(column)

    return numeric, categorical


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Create a display-safe copy with simple missing value handling."""
    cleaned = df.copy()

    for column in cleaned.columns:
        if pd.api.types.is_numeric_dtype(cleaned[column]) and not pd.api.types.is_bool_dtype(
            cleaned[column]
        ):
            median = cleaned[column].median()
            cleaned[column] = cleaned[column].fillna(0 if pd.isna(median) else median)
        else:
            mode = cleaned[column].mode(dropna=True)
            cleaned[column] = cleaned[column].fillna(mode.iloc[0] if not mode.empty else "Unknown")

    return cleaned


def detect_identifier_columns(df: pd.DataFrame) -> list:
    """Find columns that look like row identifiers rather than predictive features."""
    identifiers = []
    for column in df.columns:
        series = df[column].dropna()
        if series.empty:
            continue

        unique_ratio = series.nunique() / max(len(series), 1)
        name_hint = any(token in column.lower() for token in ("id", "uuid", "key", "email"))
        if unique_ratio >= 0.96 and (name_hint or not pd.api.types.is_numeric_dtype(series)):
            identifiers.append(column)
    return identifiers


def detect_recommendation_columns(df: pd.DataFrame) -> dict:
    """Infer user, item, and rating columns for recommendation workflows."""
    user_candidates = []
    item_candidates = []
    rating_candidates = []

    for column in df.columns:
        name = column.lower()
        unique_ratio = df[column].nunique(dropna=True) / max(len(df), 1)
        compact_name = name.replace("_", "")

        if (
            name in {"user", "user_id", "customer", "customer_id", "member", "member_id", "account", "account_id"}
            or compact_name in {"userid", "customerid", "memberid", "accountid"}
        ):
            user_candidates.append(column)
        if any(token in name for token in ("item", "product", "movie", "sku", "course", "content")):
            item_candidates.append(column)
        if pd.api.types.is_numeric_dtype(df[column]) and any(
            token in name for token in ("rating", "score", "stars", "rank")
        ):
            rating_candidates.append(column)
        elif (
            user_candidates
            and item_candidates
            and pd.api.types.is_numeric_dtype(df[column])
            and 2 <= df[column].nunique(dropna=True) <= 20
        ):
            if 0.02 <= unique_ratio <= 0.6:
                rating_candidates.append(column)

    return {
        "user": user_candidates[0] if user_candidates else None,
        "item": item_candidates[0] if item_candidates else None,
        "rating": rating_candidates[0] if rating_candidates else None,
    }


def detect_imbalance(df: pd.DataFrame, target_column: str | None) -> dict:
    """Detect class imbalance for classification-like targets."""
    if not target_column or target_column not in df.columns:
        return {"is_imbalanced": False, "message": "No target selected.", "distribution": {}}

    target = df[target_column].dropna()
    if target.empty or target.nunique() > 30:
        return {"is_imbalanced": False, "message": "Target is not category-like.", "distribution": {}}

    distribution = (target.value_counts(normalize=True) * 100).round(2)
    max_share = float(distribution.iloc[0]) if not distribution.empty else 0
    is_imbalanced = max_share >= 65
    severity = "severe" if max_share >= 85 else "moderate" if is_imbalanced else "low"
    message = (
        f"The largest class represents {max_share:.1f}% of known target rows."
        if is_imbalanced
        else "No strong target imbalance detected."
    )
    return {
        "is_imbalanced": is_imbalanced,
        "severity": severity,
        "message": message,
        "distribution": {str(k): float(v) for k, v in distribution.to_dict().items()},
    }


def detect_outliers(df: pd.DataFrame, target_column: str | None = None) -> pd.DataFrame:
    """Detect numeric outliers with the IQR rule."""
    rows = []
    for column in numeric_columns(df):
        if column == target_column:
            continue
        series = pd.to_numeric(df[column], errors="coerce").dropna()
        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            outlier_count = 0
        else:
            low = q1 - 1.5 * iqr
            high = q3 + 1.5 * iqr
            outlier_count = int(((series < low) | (series > high)).sum())

        rows.append(
            {
                "column": column,
                "outliers": outlier_count,
                "outlier_percent": round(outlier_count / max(len(series), 1) * 100, 2),
            }
        )

    columns = ["column", "outliers", "outlier_percent"]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).sort_values("outlier_percent", ascending=False).reset_index(drop=True)


def build_column_profiles(df: pd.DataFrame, target_column: str | None) -> pd.DataFrame:
    """Build detailed per-column metadata for the dashboard."""
    date_like = set(datetime_columns(df))
    text_like = set(text_columns(df))
    identifier_like = set(detect_identifier_columns(df))
    rows = []

    for column in df.columns:
        series = df[column]
        if column == target_column:
            role = "target"
        elif column in identifier_like:
            role = "identifier"
        elif column in date_like:
            role = "datetime"
        elif column in text_like:
            role = "text"
        elif pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            role = "numeric"
        else:
            role = "categorical"

        rows.append(
            {
                "column": column,
                "role": role,
                "dtype": str(series.dtype),
                "missing": int(series.isna().sum()),
                "missing_percent": round(series.isna().mean() * 100, 2),
                "unique_values": int(series.nunique(dropna=True)),
                "unique_ratio": round(series.nunique(dropna=True) / max(len(series), 1), 3),
                "sample_values": ", ".join(series.dropna().astype(str).unique()[:3]),
            }
        )

    return pd.DataFrame(rows)


def suggest_target_columns(df: pd.DataFrame) -> list:
    """Rank likely target columns from dataset shape and column names."""
    identifiers = set(detect_identifier_columns(df))
    dates = set(datetime_columns(df))
    candidates = []

    for column in df.columns:
        if column in identifiers or column in dates:
            continue

        series = df[column].dropna()
        if series.empty:
            continue

        name = column.lower()
        unique_count = series.nunique()
        unique_ratio = unique_count / max(len(series), 1)
        score = 0

        if any(token in name for token in ("target", "label", "class", "outcome", "churn", "purchased")):
            score += 40
        if pd.api.types.is_numeric_dtype(series) and unique_count > 10:
            score += 18
        if 2 <= unique_count <= 20:
            score += 25
        if unique_ratio < 0.7:
            score += 10
        if column == df.columns[-1]:
            score += 12

        candidates.append(
            {
                "column": column,
                "score": score,
                "unique_values": int(unique_count),
                "reason": "Likely target based on name, value variety, and dataset position.",
            }
        )

    return sorted(candidates, key=lambda row: row["score"], reverse=True)[:5]


def target_summary(df: pd.DataFrame, target_column: str | None) -> dict | None:
    """Summarize the selected target column."""
    if not target_column:
        return None

    target = df[target_column]
    summary = {
        "name": target_column,
        "unique_values": int(target.nunique(dropna=True)),
        "missing_values": int(target.isna().sum()),
        "dtype": str(target.dtype),
    }

    if pd.api.types.is_numeric_dtype(target):
        numeric = pd.to_numeric(target, errors="coerce")
        summary.update(
            {
                "minimum": float(numeric.min()) if numeric.notna().any() else None,
                "maximum": float(numeric.max()) if numeric.notna().any() else None,
                "mean": float(numeric.mean()) if numeric.notna().any() else None,
            }
        )
    else:
        summary["top_values"] = {str(k): int(v) for k, v in target.value_counts(dropna=True).head(5).to_dict().items()}

    return summary


def compute_health_score(
    df: pd.DataFrame,
    missing_summary: pd.DataFrame,
    outlier_summary: pd.DataFrame,
    imbalance: dict,
) -> tuple[int, str, list]:
    """Create a 0-100 dataset health score with concrete findings."""
    score = 100
    findings = []

    missing_percent = float(missing_summary["missing_percent"].mean()) if not missing_summary.empty else 0
    if missing_percent > 0:
        penalty = min(25, missing_percent * 0.8)
        score -= penalty
        findings.append(f"Average missingness is {missing_percent:.1f}%.")

    duplicate_percent = df.duplicated().mean() * 100
    if duplicate_percent > 0:
        penalty = min(15, duplicate_percent)
        score -= penalty
        findings.append(f"Duplicate rows account for {duplicate_percent:.1f}% of the dataset.")

    high_outliers = (
        outlier_summary[outlier_summary["outlier_percent"] > 5]
        if not outlier_summary.empty
        else pd.DataFrame()
    )
    if not high_outliers.empty:
        score -= min(20, len(high_outliers) * 5)
        findings.append(f"{len(high_outliers)} numeric columns have notable outlier rates.")

    if imbalance.get("is_imbalanced"):
        score -= 12 if imbalance.get("severity") == "moderate" else 20
        findings.append(imbalance["message"])

    if len(df) < 50:
        score -= 8
        findings.append("Dataset is small, so validation scores may be noisy.")

    score = int(max(0, min(100, round(score))))
    grade = "Excellent" if score >= 85 else "Good" if score >= 70 else "Needs attention" if score >= 50 else "High risk"
    if not findings:
        findings.append("Dataset is clean enough for a strong first modeling pass.")

    return score, grade, findings


def infer_task_signals(df: pd.DataFrame, target_column: str | None) -> dict:
    """Collect signals used for adaptive workflow recommendations."""
    dates = datetime_columns(df)
    texts = text_columns(df)
    rec_columns = detect_recommendation_columns(df)
    target = df[target_column].dropna() if target_column in df.columns else pd.Series(dtype=object)

    return {
        "has_target": bool(target_column),
        "datetime_columns": dates,
        "text_columns": texts,
        "recommendation_columns": rec_columns,
        "target_is_numeric": bool(pd.api.types.is_numeric_dtype(target)) if not target.empty else False,
        "target_unique_values": int(target.nunique()) if not target.empty else 0,
    }


def profile_dataset(data, target_column: str | None = None) -> dict:
    """Build the dataset intelligence profile used by the dashboard."""
    df = data.copy() if isinstance(data, pd.DataFrame) else load_dataset(data)
    df = normalize_columns(df)
    target_column = identify_target_column(df, target_column)
    numeric_cols, categorical_cols = detect_numeric_categorical_columns(df, target_column)

    missing_counts = df.isna().sum()
    missing_percent = (missing_counts / max(len(df), 1) * 100).round(2)
    missing_summary = pd.DataFrame(
        {
            "column": df.columns,
            "missing_values": missing_counts.values,
            "missing_percent": missing_percent.values,
        }
    )

    outlier_summary = detect_outliers(df, target_column)
    imbalance_summary = detect_imbalance(df, target_column)
    health_score, health_grade, health_findings = compute_health_score(
        df,
        missing_summary,
        outlier_summary,
        imbalance_summary,
    )

    return {
        "dataframe": df,
        "cleaned_dataframe": handle_missing_values(df),
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "datetime_columns": datetime_columns(df),
        "text_columns": text_columns(df),
        "identifier_columns": detect_identifier_columns(df),
        "recommendation_columns": detect_recommendation_columns(df),
        "missing_summary": missing_summary,
        "outlier_summary": outlier_summary,
        "imbalance_summary": imbalance_summary,
        "duplicate_rows": int(df.duplicated().sum()),
        "target_column": target_column,
        "target_summary": target_summary(df, target_column),
        "column_profiles": build_column_profiles(df, target_column),
        "target_candidates": suggest_target_columns(df),
        "task_signals": infer_task_signals(df, target_column),
        "health_score": health_score,
        "health_grade": health_grade,
        "health_findings": health_findings,
    }
