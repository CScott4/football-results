import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from football.backtest import backtest, summarize
from football.models.base import MAX_GOALS, ScoreModel
from football.report import write_html_report


class FixedModel(ScoreModel):
    def fit(self, history, as_of):
        self.as_of = pd.Timestamp(as_of)
        self.history = history

    def knows_team(self, team):
        return True

    def predict_matrix(self, home_team, away_team, as_of=None):
        self.asserted_as_of = as_of
        matrix = np.zeros((MAX_GOALS + 1, MAX_GOALS + 1))
        matrix[1, 0] = 0.5
        matrix[1, 1] = 0.25
        matrix[0, 1] = 0.25
        return matrix


class ModelWithOptions(FixedModel):
    def predict_matrix(self, home_team, away_team, as_of=None, promoted_home=False):
        self.promoted_home = promoted_home
        return super().predict_matrix(home_team, away_team, as_of)


class WarmStartModel(FixedModel):
    def warm_start_from(self, previous_model):
        self.previous_model = previous_model


class TrackingFitModel(FixedModel):
    def fit(self, history, as_of):
        super().fit(history, as_of)
        self.fit_dates = pd.to_datetime(history["match_date"]).tolist()
        self.prediction_dates = []

    def predict_matrix(self, home_team, away_team, as_of=None):
        self.prediction_dates.append(pd.Timestamp(as_of))
        return super().predict_matrix(home_team, away_team, as_of)


class BacktestTests(unittest.TestCase):
    def setUp(self):
        self.matches = pd.DataFrame([
            ("2024-08-01", "2024/25", "A", "B", 1, 0),
            ("2024-08-08", "2024/25", "B", "A", 0, 0),
            ("2024-08-15", "2024/25", "A", "B", 2, 1),
        ], columns=[
            "match_date", "season", "home_team", "away_team", "home_goals", "away_goals"
        ])

    def test_only_earlier_dates_are_used_for_each_fit(self):
        fitted_history = []

        def factory():
            model = FixedModel()
            original_fit = model.fit

            def record_fit(history, as_of):
                fitted_history.append((history.copy(), pd.Timestamp(as_of)))
                original_fit(history, as_of)

            model.fit = record_fit
            return model

        results = backtest(factory, self.matches, from_date="2024-08-08")
        self.assertEqual(len(results), 2)
        self.assertEqual(len(fitted_history), 2)
        for history, as_of in fitted_history:
            self.assertTrue((pd.to_datetime(history["match_date"]) < as_of).all())

    def test_next_fit_can_warm_start_from_previous_date_model(self):
        models = []

        def factory():
            model = WarmStartModel()
            models.append(model)
            return model

        backtest(factory, self.matches, from_date="2024-08-08")

        self.assertEqual(len(models), 2)
        self.assertIs(models[1].previous_model, models[0])

    def test_refit_months_reuses_fit_until_next_calendar_month(self):
        matches = pd.DataFrame([
            ("2024-07-20", "2024/25", "A", "B", 1, 0),
            ("2024-08-01", "2024/25", "A", "B", 1, 0),
            ("2024-08-15", "2024/25", "B", "A", 0, 0),
            ("2024-09-01", "2024/25", "A", "B", 2, 1),
            ("2024-10-01", "2024/25", "B", "A", 1, 1),
        ], columns=[
            "match_date", "season", "home_team", "away_team", "home_goals", "away_goals"
        ])
        models = []

        def factory():
            model = TrackingFitModel()
            models.append(model)
            return model

        results = backtest(
            factory,
            matches,
            from_date="2024-08-01",
            refit_months=1,
        )

        self.assertEqual(len(results), 4)
        self.assertEqual(len(models), 3)
        self.assertEqual(
            [model.as_of for model in models],
            list(pd.to_datetime(["2024-08-01", "2024-09-01", "2024-10-01"])),
        )
        self.assertTrue(
            all(date < models[0].as_of for date in models[0].fit_dates)
        )
        self.assertEqual(
            models[0].prediction_dates,
            list(pd.to_datetime(["2024-08-01", "2024-08-01"])),
        )

    def test_refit_months_must_be_a_positive_integer(self):
        for value in (0, -1, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                backtest(FixedModel, self.matches, refit_months=value)

    def test_progress_callback_reports_date_start_completion_and_skip(self):
        events = []
        results = backtest(
            FixedModel,
            self.matches,
            progress_callback=lambda completed, total, as_of, status: events.append(
                (completed, total, pd.Timestamp(as_of), status)
            ),
        )

        self.assertEqual(len(results), 2)
        self.assertEqual(events[0][0:2], (0, 3))
        self.assertEqual(events[0][3], "fitting")
        self.assertEqual(events[1][0:2], (1, 3))
        self.assertEqual(events[1][3], "skipped: no history")
        self.assertEqual(events[-1][0:2], (3, 3))
        self.assertEqual(events[-1][3], "complete")

    def test_summary_reports_scores(self):
        results = backtest(FixedModel, self.matches, from_date="2024-08-08")
        summary = summarize(results)
        self.assertEqual(summary["matches"], 2)
        self.assertTrue(np.allclose(
            results["home_win_probability"]
            + results["draw_probability"]
            + results["away_win_probability"],
            1.0,
        ))
        self.assertIn("scoreline_log_loss", summary)
        self.assertIn("outcome_brier_score", summary)
        first = results.iloc[0]
        self.assertAlmostEqual(first["home_expected_goals"], 0.75)
        self.assertAlmostEqual(first["away_expected_goals"], 0.5)
        self.assertEqual(len(json.loads(first["top_scorelines"])), 3)
        self.assertEqual(len(json.loads(first["score_probability_matrix"])), MAX_GOALS + 1)

    def test_html_report_contains_readable_summary_and_heatmap(self):
        results = backtest(FixedModel, self.matches, from_date="2024-08-08")
        with tempfile.TemporaryDirectory() as temp_dir:
            path = write_html_report(results, Path(temp_dir) / "reports" / "report.html")
            report = path.read_text(encoding="utf-8")
        self.assertIn("Expected goals:", report)
        self.assertIn("Top scorelines:", report)
        self.assertIn('class="heatmap"', report)
        self.assertIn("Away goals", report)

    def test_html_report_only_includes_latest_12_months(self):
        results = backtest(FixedModel, self.matches)
        results = pd.concat([results, results.iloc[[0]]], ignore_index=True)
        results["match_date"] = pd.to_datetime([
            "2024-08-14", "2024-08-15", "2025-08-15"
        ])
        with tempfile.TemporaryDirectory() as temp_dir:
            path = write_html_report(results, Path(temp_dir) / "report.html")
            report = path.read_text(encoding="utf-8")

        self.assertIn("2 matches from 2024-08-15 through 2025-08-15", report)
        self.assertNotIn("2024-08-14", report)
        self.assertIn("2024-08-15", report)
        self.assertIn("2025-08-15", report)

    def test_html_report_rejects_empty_results(self):
        with self.assertRaises(ValueError):
            write_html_report(pd.DataFrame(), "report.html")

    def test_empty_backtest_cannot_be_summarized(self):
        with self.assertRaises(ValueError):
            summarize(pd.DataFrame())

    def test_prediction_options_are_forwarded_to_model(self):
        models = []

        def factory():
            model = ModelWithOptions()
            models.append(model)
            return model

        backtest(
            factory,
            self.matches,
            from_date="2024-08-08",
            prediction_options=lambda model, match, as_of: {
                "promoted_home": match.home_team == "B"
            },
        )
        self.assertTrue(models[0].promoted_home)


if __name__ == "__main__":
    unittest.main()
