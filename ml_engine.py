"""Adaptive model training engine for tabular, clustering, NLP, time-series, and recommendations."""

from __future__ import annotations

import os
import pickle
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from data_profiler import detect_recommendation_columns
from utils.preprocessing import preprocess_train_test, text_columns


RANDOM_STATE = 42
ARTIFACT_DIR = Path("artifacts")


def _empty_result(status: str, message: str) -> dict:
    return {
        "status": status,
        "message": message,
        "results": pd.DataFrame(),
        "feature_importance": pd.DataFrame(),
    }


def _safe_train_test_split(features, target, problem_type):
    """Create a stable split even for small or uneven datasets."""
    if len(features) < 8:
        return features, features, target, target

    test_size = 0.25 if len(features) < 60 else 0.2
    stratify = None

    if problem_type in {"classification", "nlp"}:
        class_counts = target.value_counts()
        enough_per_class = len(class_counts) > 1 and class_counts.min() >= 2
        enough_test_slots = int(round(len(target) * test_size)) >= len(class_counts)
        if enough_per_class and enough_test_slots:
            stratify = target

    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )


def _classification_metrics(y_true, predictions, probabilities=None, labels=None) -> dict:
    """Calculate classification metrics, including ROC-AUC when possible."""
    metrics = {
        "accuracy": round(accuracy_score(y_true, predictions), 4),
        "precision": round(precision_score(y_true, predictions, average="weighted", zero_division=0), 4),
        "recall": round(recall_score(y_true, predictions, average="weighted", zero_division=0), 4),
        "f1_score": round(f1_score(y_true, predictions, average="weighted", zero_division=0), 4),
        "roc_auc": None,
    }

    if probabilities is None:
        return metrics

    try:
        if probabilities.shape[1] == 2:
            metrics["roc_auc"] = round(roc_auc_score(y_true, probabilities[:, 1]), 4)
        else:
            metrics["roc_auc"] = round(
                roc_auc_score(
                    y_true,
                    probabilities,
                    multi_class="ovr",
                    average="weighted",
                    labels=labels,
                ),
                4,
            )
    except Exception:
        metrics["roc_auc"] = None

    return metrics


def _regression_metrics(y_true, predictions) -> dict:
    """Calculate regression metrics."""
    rmse = float(np.sqrt(mean_squared_error(y_true, predictions)))
    try:
        r2 = float(r2_score(y_true, predictions))
    except Exception:
        r2 = 0.0
    if not np.isfinite(r2):
        r2 = 0.0

    return {
        "r2_score": round(r2, 4),
        "mean_absolute_error": round(float(mean_absolute_error(y_true, predictions)), 4),
        "rmse": round(rmse, 4),
    }


def _mape(y_true, predictions) -> float | None:
    y_true = np.asarray(y_true, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    nonzero = y_true != 0
    if not nonzero.any():
        return None
    return round(float(np.mean(np.abs((y_true[nonzero] - predictions[nonzero]) / y_true[nonzero])) * 100), 4)


def _feature_importance(model, feature_names) -> pd.DataFrame:
    """Extract model importance values when the model exposes them."""
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    elif hasattr(model, "coef_"):
        coefficients = np.asarray(model.coef_)
        importance = np.mean(np.abs(coefficients), axis=0) if coefficients.ndim > 1 else np.abs(coefficients)
    else:
        importance = np.zeros(len(feature_names))

    importance_df = pd.DataFrame({"feature": feature_names, "importance": importance})
    return importance_df.sort_values("importance", ascending=False).head(20).reset_index(drop=True)


def _select_best_model(results: list[dict], problem_type: str) -> dict:
    """Pick the strongest model by the primary task metric."""
    if problem_type in {"classification", "nlp"}:
        return max(results, key=lambda item: item["metrics"].get("f1_score", 0))
    if problem_type in {"regression", "time_series"}:
        return min(results, key=lambda item: item["metrics"].get("rmse", np.inf))
    return results[0]


def _save_model_bundle(bundle: dict) -> str:
    """Persist the best model bundle for deployment-style handoff."""
    ARTIFACT_DIR.mkdir(exist_ok=True)
    filename = f"{bundle['problem_type']}_{bundle['model_name'].lower().replace(' ', '_')}.pkl"
    path = ARTIFACT_DIR / filename
    with path.open("wb") as handle:
        pickle.dump(bundle, handle)
    return str(path)


def _confusion_matrix_df(y_true, predictions, labels) -> pd.DataFrame:
    matrix = confusion_matrix(y_true, predictions, labels=labels)
    return pd.DataFrame(matrix, index=[f"actual_{label}" for label in labels], columns=[f"pred_{label}" for label in labels])


def _train_tabular_models(df: pd.DataFrame, target_column: str, problem_type: str) -> dict:
    working_df = df.dropna(subset=[target_column]).copy()
    if working_df.empty:
        return _empty_result("error", "The target column has no usable values after removing missing rows.")

    features = working_df.drop(columns=[target_column])
    target = working_df[target_column]

    if features.shape[1] == 0:
        return _empty_result("error", "At least one feature column is needed to train a model.")

    if problem_type == "regression":
        target = pd.to_numeric(target, errors="coerce")
        usable_rows = target.notna()
        features = features.loc[usable_rows]
        target = target.loc[usable_rows]

    if len(features) < 2:
        return _empty_result("error", "At least two usable rows are needed to train and evaluate a model.")

    if problem_type == "classification" and target.nunique() < 2:
        return _empty_result("error", "Classification needs at least two target classes.")

    X_train, X_test, y_train, y_test = _safe_train_test_split(features, target, problem_type)
    if problem_type == "classification" and y_train.nunique() < 2:
        X_train, X_test, y_train, y_test = features, features, target, target

    X_train_processed, X_test_processed, preprocessing_metadata = preprocess_train_test(X_train, X_test)
    if X_train_processed.shape[1] == 0:
        return _empty_result("error", "No usable feature columns were available after preprocessing.")

    if problem_type == "classification":
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1500),
            "Random Forest Classifier": RandomForestClassifier(
                n_estimators=160,
                random_state=RANDOM_STATE,
                class_weight="balanced",
                n_jobs=1,
            ),
            "Gradient Boosting Classifier": GradientBoostingClassifier(random_state=RANDOM_STATE),
        }
    else:
        models = {
            "Linear Regression": LinearRegression(),
            "Random Forest Regressor": RandomForestRegressor(n_estimators=160, random_state=RANDOM_STATE, n_jobs=1),
            "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=RANDOM_STATE),
        }

    trained_results = []
    result_rows = []
    labels = sorted(target.dropna().unique().tolist()) if problem_type == "classification" else None

    for model_name, model in models.items():
        model.fit(X_train_processed, y_train)
        predictions = model.predict(X_test_processed)

        if problem_type == "classification":
            probabilities = model.predict_proba(X_test_processed) if hasattr(model, "predict_proba") else None
            metrics = _classification_metrics(y_test, predictions, probabilities, getattr(model, "classes_", labels))
        else:
            metrics = _regression_metrics(y_test, predictions)

        trained_results.append(
            {
                "model_name": model_name,
                "model": model,
                "metrics": metrics,
                "predictions": predictions,
            }
        )
        result_rows.append({"model": model_name, **metrics})

    best = _select_best_model(trained_results, problem_type)
    feature_importance = _feature_importance(best["model"], X_train_processed.columns)
    bundle_path = _save_model_bundle(
        {
            "problem_type": problem_type,
            "model_name": best["model_name"],
            "model": best["model"],
            "preprocessor": preprocessing_metadata,
            "features": list(X_train_processed.columns),
        }
    )

    output = {
        "status": "trained",
        "problem_type": problem_type,
        "target_column": target_column,
        "results": pd.DataFrame(result_rows),
        "best_model_name": best["model_name"],
        "best_metrics": best["metrics"],
        "feature_importance": feature_importance,
        "artifact_path": bundle_path,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_names": list(X_train_processed.columns),
    }

    if problem_type == "classification":
        output["confusion_matrix"] = _confusion_matrix_df(y_test, best["predictions"], getattr(best["model"], "classes_", labels))

    return output


def _train_clustering(df: pd.DataFrame) -> dict:
    features = df.copy()
    if features.shape[1] == 0 or len(features) < 3:
        return _empty_result("error", "Clustering needs at least three rows and one feature column.")

    processed, _, metadata = preprocess_train_test(features, features)
    if processed.shape[1] == 0:
        return _empty_result("error", "No usable feature columns were available for clustering.")

    n_clusters = min(5, max(2, int(np.sqrt(len(processed) / 2))))
    n_clusters = min(n_clusters, len(processed) - 1)
    model = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10)
    labels = model.fit_predict(processed)
    score = silhouette_score(processed, labels) if len(set(labels)) > 1 else 0.0
    cluster_counts = pd.Series(labels).value_counts().sort_index()

    numeric_df = df.select_dtypes(include="number").copy()
    cluster_profile = pd.DataFrame()
    if not numeric_df.empty:
        cluster_profile = numeric_df.assign(cluster=labels).groupby("cluster").mean(numeric_only=True).round(3)

    bundle_path = _save_model_bundle(
        {
            "problem_type": "clustering",
            "model_name": "K-Means Clustering",
            "model": model,
            "preprocessor": metadata,
            "features": list(processed.columns),
        }
    )

    return {
        "status": "trained",
        "problem_type": "clustering",
        "best_model_name": "K-Means Clustering",
        "best_metrics": {"silhouette_score": round(float(score), 4), "clusters": int(n_clusters)},
        "results": pd.DataFrame(
            [{"model": "K-Means Clustering", "silhouette_score": round(float(score), 4), "clusters": n_clusters}]
        ),
        "cluster_assignments": pd.DataFrame({"row": np.arange(len(labels)), "cluster": labels}).head(200),
        "cluster_counts": pd.DataFrame({"cluster": cluster_counts.index, "rows": cluster_counts.values}),
        "cluster_profile": cluster_profile,
        "feature_importance": pd.DataFrame(),
        "artifact_path": bundle_path,
        "train_rows": int(len(processed)),
        "test_rows": 0,
    }


def _make_time_series_features(df: pd.DataFrame, target_column: str, time_column: str) -> pd.DataFrame:
    series_df = df[[time_column, target_column]].copy()
    series_df[time_column] = pd.to_datetime(series_df[time_column], errors="coerce")
    series_df[target_column] = pd.to_numeric(series_df[target_column], errors="coerce")
    series_df = series_df.dropna().sort_values(time_column)

    series_df["lag_1"] = series_df[target_column].shift(1)
    series_df["lag_2"] = series_df[target_column].shift(2)
    series_df["lag_3"] = series_df[target_column].shift(3)
    series_df["rolling_mean_3"] = series_df[target_column].shift(1).rolling(3).mean()
    series_df["month"] = series_df[time_column].dt.month
    series_df["dayofweek"] = series_df[time_column].dt.dayofweek
    series_df["time_index"] = np.arange(len(series_df))
    return series_df.dropna().reset_index(drop=True)


def _train_time_series(df: pd.DataFrame, target_column: str, time_column: str | None) -> dict:
    if not time_column:
        return _empty_result("error", "Time-series forecasting needs a datetime column.")
    if target_column not in df.columns or time_column not in df.columns:
        return _empty_result("error", "The selected time-series columns were not found.")

    prepared = _make_time_series_features(df, target_column, time_column)
    if len(prepared) < 8:
        return _empty_result("error", "Time-series forecasting needs at least eight ordered rows after lag creation.")

    feature_columns = ["lag_1", "lag_2", "lag_3", "rolling_mean_3", "month", "dayofweek", "time_index"]
    split_index = max(1, int(len(prepared) * 0.8))
    train = prepared.iloc[:split_index]
    test = prepared.iloc[split_index:] if split_index < len(prepared) else prepared.iloc[-1:]

    X_train = train[feature_columns]
    y_train = train[target_column]
    X_test = test[feature_columns]
    y_test = test[target_column]

    models = {
        "Lagged Linear Regression": LinearRegression(),
        "Random Forest Forecaster": RandomForestRegressor(n_estimators=160, random_state=RANDOM_STATE, n_jobs=1),
    }
    trained_results = []
    result_rows = []

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metrics = _regression_metrics(y_test, predictions)
        metrics["mape"] = _mape(y_test, predictions)
        trained_results.append({"model_name": model_name, "model": model, "metrics": metrics, "predictions": predictions})
        result_rows.append({"model": model_name, **metrics})

    best = _select_best_model(trained_results, "time_series")
    forecast_df = pd.DataFrame(
        {
            "time": test[time_column].astype(str).values,
            "actual": y_test.values,
            "predicted": best["predictions"],
        }
    )
    bundle_path = _save_model_bundle(
        {
            "problem_type": "time_series",
            "model_name": best["model_name"],
            "model": best["model"],
            "feature_columns": feature_columns,
            "time_column": time_column,
            "target_column": target_column,
        }
    )

    return {
        "status": "trained",
        "problem_type": "time_series",
        "target_column": target_column,
        "time_column": time_column,
        "best_model_name": best["model_name"],
        "best_metrics": best["metrics"],
        "results": pd.DataFrame(result_rows),
        "forecast": forecast_df,
        "feature_importance": _feature_importance(best["model"], feature_columns),
        "artifact_path": bundle_path,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
    }


def _train_nlp(df: pd.DataFrame, target_column: str, text_column: str | None) -> dict:
    if not text_column:
        candidates = [column for column in text_columns(df) if column != target_column]
        text_column = candidates[0] if candidates else None
    if not text_column or text_column not in df.columns:
        return _empty_result("error", "NLP workflow needs a free-text column.")
    if target_column not in df.columns:
        return _empty_result("error", "NLP workflow needs a target label column.")

    working_df = df[[text_column, target_column]].dropna().copy()
    if len(working_df) < 4 or working_df[target_column].nunique() < 2:
        return _empty_result("error", "NLP classification needs at least two labels and several text rows.")

    X_train, X_test, y_train, y_test = _safe_train_test_split(
        working_df[text_column].astype(str),
        working_df[target_column],
        "nlp",
    )
    if y_train.nunique() < 2:
        X_train, X_test, y_train, y_test = (
            working_df[text_column].astype(str),
            working_df[text_column].astype(str),
            working_df[target_column],
            working_df[target_column],
        )

    models = {
        "TF-IDF Logistic Regression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=800, stop_words="english", ngram_range=(1, 2))),
                ("model", LogisticRegression(max_iter=1500)),
            ]
        ),
        "TF-IDF Random Forest": Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=500, stop_words="english")),
                ("model", RandomForestClassifier(n_estimators=120, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=1)),
            ]
        ),
    }

    trained_results = []
    result_rows = []

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
        metrics = _classification_metrics(y_test, predictions, probabilities, getattr(model.named_steps["model"], "classes_", None))
        trained_results.append({"model_name": model_name, "model": model, "metrics": metrics, "predictions": predictions})
        result_rows.append({"model": model_name, **metrics})

    best = _select_best_model(trained_results, "nlp")
    labels = getattr(best["model"].named_steps["model"], "classes_", sorted(working_df[target_column].unique()))
    terms = best["model"].named_steps["tfidf"].get_feature_names_out()
    feature_importance = _feature_importance(best["model"].named_steps["model"], terms)
    bundle_path = _save_model_bundle(
        {
            "problem_type": "nlp",
            "model_name": best["model_name"],
            "model": best["model"],
            "text_column": text_column,
            "target_column": target_column,
        }
    )

    return {
        "status": "trained",
        "problem_type": "nlp",
        "target_column": target_column,
        "text_column": text_column,
        "results": pd.DataFrame(result_rows),
        "best_model_name": best["model_name"],
        "best_metrics": best["metrics"],
        "feature_importance": feature_importance,
        "confusion_matrix": _confusion_matrix_df(y_test, best["predictions"], labels),
        "artifact_path": bundle_path,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }


def _train_recommendation(df: pd.DataFrame, target_column: str | None, recommendation_columns: dict | None) -> dict:
    columns = recommendation_columns or detect_recommendation_columns(df)
    user_col = columns.get("user")
    item_col = columns.get("item")
    rating_col = columns.get("rating") or target_column

    if not user_col or not item_col or not rating_col:
        return _empty_result("error", "Recommendation workflow needs user, item, and rating columns.")

    working_df = df[[user_col, item_col, rating_col]].dropna().copy()
    working_df[rating_col] = pd.to_numeric(working_df[rating_col], errors="coerce")
    working_df = working_df.dropna()
    if len(working_df) < 5:
        return _empty_result("error", "Recommendation workflow needs at least five user-item-rating rows.")

    train, test = train_test_split(working_df, test_size=0.25, random_state=RANDOM_STATE)
    global_mean = float(train[rating_col].mean())
    user_mean = train.groupby(user_col)[rating_col].mean().to_dict()
    item_mean = train.groupby(item_col)[rating_col].mean().to_dict()

    def predict(row):
        user_score = user_mean.get(row[user_col], global_mean)
        item_score = item_mean.get(row[item_col], global_mean)
        return (user_score + item_score + global_mean) / 3

    predictions = test.apply(predict, axis=1)
    metrics = {
        "mean_absolute_error": round(float(mean_absolute_error(test[rating_col], predictions)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(test[rating_col], predictions))), 4),
    }
    top_items = (
        train.groupby(item_col)[rating_col]
        .agg(["mean", "count"])
        .sort_values(["mean", "count"], ascending=False)
        .head(10)
        .reset_index()
        .rename(columns={"mean": "average_rating", "count": "ratings"})
    )
    bundle_path = _save_model_bundle(
        {
            "problem_type": "recommendation",
            "model_name": "User-Item Baseline Recommender",
            "global_mean": global_mean,
            "user_mean": user_mean,
            "item_mean": item_mean,
            "columns": {"user": user_col, "item": item_col, "rating": rating_col},
        }
    )

    return {
        "status": "trained",
        "problem_type": "recommendation",
        "target_column": rating_col,
        "best_model_name": "User-Item Baseline Recommender",
        "best_metrics": metrics,
        "results": pd.DataFrame([{"model": "User-Item Baseline Recommender", **metrics}]),
        "top_recommendations": top_items,
        "feature_importance": pd.DataFrame(),
        "artifact_path": bundle_path,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "recommendation_columns": {"user": user_col, "item": item_col, "rating": rating_col},
    }


def train_models(
    df: pd.DataFrame,
    target_column: str | None,
    problem_type: str,
    time_column: str | None = None,
    text_column: str | None = None,
    recommendation_columns: dict | None = None,
) -> dict:
    """Train the right workflow for the detected problem type."""
    if problem_type in {"classification", "regression"}:
        if not target_column:
            return _empty_result("error", "A target column is required for supervised training.")
        return _train_tabular_models(df, target_column, problem_type)

    if problem_type == "clustering":
        features = df.drop(columns=[target_column], errors="ignore") if target_column else df
        return _train_clustering(features)

    if problem_type == "time_series":
        if not target_column:
            return _empty_result("error", "Time-series forecasting needs a numeric target column.")
        return _train_time_series(df, target_column, time_column)

    if problem_type == "nlp":
        if not target_column:
            return _empty_result("error", "NLP classification needs a target column.")
        return _train_nlp(df, target_column, text_column)

    if problem_type == "recommendation":
        return _train_recommendation(df, target_column, recommendation_columns)

    return _empty_result("skipped", f"Workflow '{problem_type}' is not supported yet.")
