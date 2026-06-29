"""Reusable preprocessing helpers for the adaptive AutoML copilot."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


MAX_CATEGORY_LEVELS = 40


@dataclass
class PreprocessorMetadata:
    """Serializable preprocessing state learned from training rows."""

    fill_values: dict
    numeric_columns: list
    categorical_columns: list
    datetime_columns: list
    text_columns: list
    encoded_columns: list
    category_maps: dict
    scaler: StandardScaler | None


def normalize_column_name(column: object) -> str:
    """Create a readable, stable column name."""
    cleaned = re.sub(r"\s+", "_", str(column).strip())
    cleaned = re.sub(r"[^0-9A-Za-z_]+", "_", cleaned)
    cleaned = cleaned.strip("_")
    return cleaned or "column"


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize columns and make duplicate names unique."""
    normalized = []
    seen = {}
    for column in df.columns:
        base = normalize_column_name(column)
        count = seen.get(base, 0)
        seen[base] = count + 1
        normalized.append(base if count == 0 else f"{base}_{count + 1}")

    cleaned = df.copy()
    cleaned.columns = normalized
    return cleaned


def numeric_columns(df: pd.DataFrame) -> list:
    """Return numeric columns, treating booleans as categories."""
    return [
        column
        for column in df.columns
        if pd.api.types.is_numeric_dtype(df[column])
        and not pd.api.types.is_bool_dtype(df[column])
    ]


def datetime_columns(df: pd.DataFrame, threshold: float = 0.78) -> list:
    """Detect datetime-like object columns without touching obvious numeric columns."""
    detected = []
    for column in df.columns:
        series = df[column].dropna()
        if series.empty:
            continue

        if pd.api.types.is_datetime64_any_dtype(series):
            detected.append(column)
            continue

        if pd.api.types.is_numeric_dtype(series):
            continue

        name_hint = any(token in column.lower() for token in ("date", "time", "day", "month", "year"))
        sample = series.astype(str).head(200)
        value_hint = sample.str.contains(
            r"(?:\d{4}[-/]\d{1,2}[-/]\d{1,2})|(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4})",
            regex=True,
        ).mean()
        if not name_hint and value_hint < 0.6:
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(sample, errors="coerce")
        parse_rate = parsed.notna().mean()
        if parse_rate >= threshold and (name_hint or parse_rate >= 0.9):
            detected.append(column)

    return detected


def text_columns(df: pd.DataFrame, threshold: int = 32) -> list:
    """Detect free-text columns that should not become huge one-hot matrices."""
    detected = []
    date_like = set(datetime_columns(df))

    for column in df.columns:
        if column in date_like:
            continue
        if pd.api.types.is_numeric_dtype(df[column]):
            continue

        series = df[column].dropna().astype(str)
        if series.empty:
            continue

        avg_length = series.str.len().mean()
        avg_words = series.str.split().str.len().mean()
        unique_ratio = series.nunique() / max(len(series), 1)
        if avg_length >= threshold or (avg_words >= 5 and unique_ratio > 0.35):
            detected.append(column)

    return detected


def categorical_columns(df: pd.DataFrame) -> list:
    """Return columns that should be one-hot encoded for tabular models."""
    excluded = set(numeric_columns(df)) | set(datetime_columns(df)) | set(text_columns(df))
    return [column for column in df.columns if column not in excluded]


def handle_missing_values(df: pd.DataFrame, fill_values: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Fill missing feature values with learned values or learn new values."""
    cleaned = df.copy()
    learned_values = {} if fill_values is None else dict(fill_values)

    for column in cleaned.columns:
        if fill_values is None:
            if pd.api.types.is_numeric_dtype(cleaned[column]) and not pd.api.types.is_bool_dtype(
                cleaned[column]
            ):
                value = cleaned[column].median()
                learned_values[column] = 0 if pd.isna(value) else value
            else:
                mode = cleaned[column].mode(dropna=True)
                learned_values[column] = mode.iloc[0] if not mode.empty else "Unknown"

        cleaned[column] = cleaned[column].fillna(learned_values.get(column, "Unknown"))

    return cleaned, learned_values


def expand_datetime_features(
    df: pd.DataFrame,
    detected_datetime_columns: list | None = None,
) -> pd.DataFrame:
    """Convert datetime columns into compact calendar features."""
    expanded = df.copy()
    detected_datetime_columns = detected_datetime_columns or datetime_columns(expanded)

    for column in detected_datetime_columns:
        if column not in expanded.columns:
            continue

        parsed = pd.to_datetime(expanded[column], errors="coerce")
        expanded[f"{column}_year"] = parsed.dt.year.fillna(parsed.dt.year.median()).fillna(0)
        expanded[f"{column}_month"] = parsed.dt.month.fillna(0)
        expanded[f"{column}_day"] = parsed.dt.day.fillna(0)
        expanded[f"{column}_dayofweek"] = parsed.dt.dayofweek.fillna(0)
        expanded = expanded.drop(columns=[column])

    return expanded


def expand_text_features(df: pd.DataFrame, detected_text_columns: list | None = None) -> pd.DataFrame:
    """Convert free-text columns into simple length and word-count signals."""
    expanded = df.copy()
    detected_text_columns = detected_text_columns or text_columns(expanded)

    for column in detected_text_columns:
        if column not in expanded.columns:
            continue

        text = expanded[column].fillna("").astype(str)
        expanded[f"{column}_length"] = text.str.len()
        expanded[f"{column}_word_count"] = text.str.split().str.len()
        expanded = expanded.drop(columns=[column])

    return expanded


def learn_category_maps(df: pd.DataFrame, columns: list) -> dict:
    """Remember common levels and group rare levels into an Other bucket."""
    maps = {}
    for column in columns:
        if column not in df.columns:
            continue

        top_values = (
            df[column]
            .fillna("Unknown")
            .astype(str)
            .value_counts()
            .head(MAX_CATEGORY_LEVELS)
            .index
            .tolist()
        )
        maps[column] = set(top_values)

    return maps


def apply_category_maps(df: pd.DataFrame, category_maps: dict) -> pd.DataFrame:
    """Apply learned category maps to cap one-hot width."""
    mapped = df.copy()
    for column, allowed_values in category_maps.items():
        if column not in mapped.columns:
            continue
        values = mapped[column].fillna("Unknown").astype(str)
        mapped[column] = np.where(values.isin(allowed_values), values, "Other")
    return mapped


def encode_categorical_variables(
    df: pd.DataFrame,
    categorical_columns_input: list | None = None,
    encoded_columns: list | None = None,
    category_maps: dict | None = None,
) -> tuple[pd.DataFrame, list]:
    """One-hot encode categorical columns and optionally align to known columns."""
    prepared = df.copy()
    categorical_columns_input = categorical_columns_input or categorical_columns(prepared)
    available_columns = [column for column in categorical_columns_input if column in prepared.columns]

    if category_maps:
        prepared = apply_category_maps(prepared, category_maps)

    for column in available_columns:
        prepared[column] = prepared[column].fillna("Unknown").astype(str)

    encoded = pd.get_dummies(prepared, columns=available_columns, dtype=float)
    encoded = encoded.replace([np.inf, -np.inf], np.nan).fillna(0)

    if encoded_columns is not None:
        encoded = encoded.reindex(columns=encoded_columns, fill_value=0)

    return encoded.astype(float), list(encoded.columns)


def scale_numerical_features(
    df: pd.DataFrame,
    numerical_columns: list | None = None,
    scaler: StandardScaler | None = None,
) -> tuple[pd.DataFrame, StandardScaler | None]:
    """Scale numeric columns while leaving one-hot columns untouched."""
    scaled = df.copy()
    numerical_columns = [column for column in (numerical_columns or []) if column in scaled.columns]

    if not numerical_columns:
        return scaled.astype(float), scaler

    if scaler is None:
        scaler = StandardScaler()
        scaled[numerical_columns] = scaler.fit_transform(scaled[numerical_columns])
    else:
        scaled[numerical_columns] = scaler.transform(scaled[numerical_columns])

    return scaled.astype(float), scaler


def fit_preprocessor(train_features: pd.DataFrame) -> tuple[pd.DataFrame, PreprocessorMetadata]:
    """Learn preprocessing settings from training features."""
    features = train_features.copy()
    detected_datetime_columns = datetime_columns(features)
    detected_text_columns = text_columns(features)

    features = expand_datetime_features(features, detected_datetime_columns)
    features = expand_text_features(features, detected_text_columns)

    fill_ready, fill_values = handle_missing_values(features)
    numeric = numeric_columns(fill_ready)
    categorical = categorical_columns(fill_ready)
    category_maps = learn_category_maps(fill_ready, categorical)
    encoded, encoded_columns = encode_categorical_variables(fill_ready, categorical, category_maps=category_maps)
    scaled, scaler = scale_numerical_features(encoded, numeric)

    metadata = PreprocessorMetadata(
        fill_values=fill_values,
        numeric_columns=numeric,
        categorical_columns=categorical,
        datetime_columns=detected_datetime_columns,
        text_columns=detected_text_columns,
        encoded_columns=encoded_columns,
        category_maps=category_maps,
        scaler=scaler,
    )
    return scaled, metadata


def transform_features(features: pd.DataFrame, metadata: PreprocessorMetadata) -> pd.DataFrame:
    """Apply learned preprocessing settings to new feature rows."""
    prepared = expand_datetime_features(features, metadata.datetime_columns)
    prepared = expand_text_features(prepared, metadata.text_columns)
    filled, _ = handle_missing_values(prepared, metadata.fill_values)
    encoded, _ = encode_categorical_variables(
        filled,
        metadata.categorical_columns,
        metadata.encoded_columns,
        metadata.category_maps,
    )
    scaled, _ = scale_numerical_features(encoded, metadata.numeric_columns, metadata.scaler)
    return scaled


def preprocess_train_test(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, PreprocessorMetadata]:
    """Fit preprocessing on train rows and apply the same steps to test rows."""
    train_processed, metadata = fit_preprocessor(train_features)
    test_processed = transform_features(test_features, metadata)
    return train_processed, test_processed, metadata
