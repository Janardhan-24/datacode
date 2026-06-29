"""Regression tests for the adaptive AutoML workflows."""

import unittest

import numpy as np
import pandas as pd

from ai_assistant import answer_dataset_question
from data_profiler import profile_dataset
from ml_engine import train_models
from recommender import detect_problem_type


class AutoMLPipelineTests(unittest.TestCase):
    def test_classification_pipeline(self):
        df = pd.read_csv("sample_data.csv")
        profile = profile_dataset(df, "purchased")
        problem = detect_problem_type(df, "purchased")
        result = train_models(df, "purchased", problem["problem_type"])

        self.assertEqual(problem["problem_type"], "classification")
        self.assertEqual(result["status"], "trained")
        self.assertIn("f1_score", result["results"].columns)
        self.assertGreaterEqual(profile["health_score"], 0)

    def test_regression_pipeline(self):
        df = pd.DataFrame(
            {
                "age": np.arange(20, 80),
                "income": np.arange(20, 80) * 1000,
                "segment": ["A", "B", "C"] * 20,
                "spend": np.arange(20, 80) * 8.5 + 12,
            }
        )
        problem = detect_problem_type(df, "spend")
        result = train_models(df, "spend", problem["problem_type"])

        self.assertEqual(problem["problem_type"], "regression")
        self.assertEqual(result["status"], "trained")
        self.assertIn("rmse", result["results"].columns)

    def test_clustering_pipeline(self):
        df = pd.DataFrame(
            {
                "x": [1, 1.2, 0.9, 8, 8.3, 7.8, 15, 15.5, 14.8],
                "y": [1, 1.1, 0.8, 8, 7.7, 8.2, 2, 2.2, 1.8],
                "group_hint": ["low"] * 3 + ["mid"] * 3 + ["high"] * 3,
            }
        )
        result = train_models(df, None, "clustering")

        self.assertEqual(result["status"], "trained")
        self.assertIn("silhouette_score", result["results"].columns)

    def test_time_series_pipeline(self):
        dates = pd.date_range("2025-01-01", periods=32, freq="D")
        values = np.linspace(100, 140, 32) + np.sin(np.arange(32)) * 2
        df = pd.DataFrame({"date": dates.astype(str), "sales": values})
        result = train_models(df, "sales", "time_series", time_column="date")

        self.assertEqual(result["status"], "trained")
        self.assertIn("mape", result["results"].columns)

    def test_nlp_pipeline(self):
        df = pd.DataFrame(
            {
                "review": [
                    "great product fast delivery",
                    "excellent value and useful",
                    "bad quality and broken",
                    "terrible support experience",
                    "great support and useful product",
                    "bad delivery and damaged item",
                    "excellent product quality",
                    "terrible value broken item",
                ],
                "sentiment": ["positive", "positive", "negative", "negative", "positive", "negative", "positive", "negative"],
            }
        )
        result = train_models(df, "sentiment", "nlp", text_column="review")

        self.assertEqual(result["status"], "trained")
        self.assertIn("accuracy", result["results"].columns)

    def test_recommendation_pipeline(self):
        df = pd.DataFrame(
            {
                "user_id": ["u1", "u1", "u2", "u2", "u3", "u3", "u4", "u4"],
                "item_id": ["a", "b", "a", "c", "b", "c", "a", "d"],
                "rating": [5, 3, 4, 2, 5, 4, 3, 5],
            }
        )
        result = train_models(
            df,
            "rating",
            "recommendation",
            recommendation_columns={"user": "user_id", "item": "item_id", "rating": "rating"},
        )

        self.assertEqual(result["status"], "trained")
        self.assertIn("top_recommendations", result)

    def test_assistant_answers(self):
        df = pd.read_csv("sample_data.csv")
        profile = profile_dataset(df, "purchased")
        problem = detect_problem_type(df, "purchased")
        result = train_models(df, "purchased", "classification")
        answer = answer_dataset_question("why did this model win?", profile, problem, result)

        self.assertIn("workflow", answer.lower())


if __name__ == "__main__":
    unittest.main()
