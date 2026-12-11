import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from football.cli import _terminal_progress, main
from football.models.league_average import LeagueAverageModel
from football.registry import MODEL_REGISTRY, create_model, resolve_model_options


class CliTests(unittest.TestCase):
    def setUp(self):
        self.matches = pd.DataFrame([
            ("2023/24", "2023-08-01", "A", "B", 1, 0),
            ("2023/24", "2023-08-08", "B", "A", 1, 1),
            ("2024/25", "2024-08-01", "A", "C", 2, 0),
            ("2024/25", "2024-08-08", "C", "A", 0, 1),
            ("2024/25", "2024-08-15", "B", "C", 1, 0),
            ("2024/25", "2024-08-22", "A", "B", 1, 1),
        ], columns=[
            "season", "match_date", "home_team", "away_team", "home_goals", "away_goals"
        ])

    def _create_database(self, path):
        with closing(sqlite3.connect(path)) as connection:
            self.matches.to_sql("matches", connection, index=False)
            connection.commit()

    def test_registry_lists_all_built_in_models(self):
        self.assertIn("poisson", MODEL_REGISTRY)
        self.assertIn("dixon-coles", MODEL_REGISTRY)
        self.assertIn("league-average", MODEL_REGISTRY)
        self.assertIsInstance(create_model("league-average"), LeagueAverageModel)
        self.assertEqual(
            resolve_model_options("poisson"),
            {"ridge": 0.5, "window_months": 12},
        )
        self.assertEqual(
            resolve_model_options("poisson", {"ridge": 0.25}),
            {"ridge": 0.25, "window_months": 12},
        )

    def test_league_average_fit_uses_only_pre_date_matches(self):
        model = LeagueAverageModel()
        model.fit(self.matches, "2024-08-15")
        self.assertAlmostEqual(model.home_goals, 1.0)
        self.assertAlmostEqual(model.away_goals, 0.5)

    def test_compare_exports_metrics_results_and_recent_reports(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            database = root / "football.db"
            self._create_database(database)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                main([
                    "compare",
                    "--models", "poisson,dixon-coles,league-average",
                    "--database", str(database),
                    "--from-date", "2024-08-15",
                    "--refit-months", "1",
                    "--results", str(root / "results.csv"),
                    "--summary", str(root / "summary.csv"),
                    "--report-dir", str(root / "reports"),
                ])

            summary = pd.read_csv(root / "summary.csv")
            results = pd.read_csv(root / "results.csv")
            metadata = json.loads((root / "results.json").read_text(encoding="utf-8"))
            expected_models = {"poisson", "dixon-coles", "league-average"}
            self.assertEqual(set(summary["model"]), expected_models)
            self.assertEqual(set(results["model"]), expected_models)
            self.assertNotIn("score_probability_matrix", results.columns)
            self.assertEqual(
                metadata["models"], ["poisson", "dixon-coles", "league-average"]
            )
            self.assertEqual(metadata["model_options"]["poisson"]["ridge"], 0.5)
            self.assertEqual(
                metadata["model_options"]["poisson"]["window_months"], 12
            )
            self.assertEqual(metadata["refit_months"], 1)
            self.assertTrue((root / "reports" / "poisson.html").exists())
            self.assertTrue((root / "reports" / "dixon-coles.html").exists())
            self.assertTrue((root / "reports" / "league-average.html").exists())
            self.assertIn("outcome_brier_score", stdout.getvalue())

    def test_predict_displays_fixture_probabilities(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database = Path(temp_dir) / "football.db"
            self._create_database(database)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                main([
                    "predict",
                    "--model", "league-average",
                    "--database", str(database),
                    "--home-team", "A",
                    "--away-team", "B",
                    "--date", "2024-08-15",
                ])
            output = stdout.getvalue()
            self.assertIn("A vs B | 2024-08-15 | league-average", output)
            self.assertIn("Expected goals:", output)
            self.assertIn("Home win", output)
            self.assertIn("Most likely scorelines:", output)

    def test_terminal_progress_bar_updates_and_finishes_line(self):
        stderr = io.StringIO()
        stderr.isatty = lambda: True
        with patch("football.cli.sys.stderr", stderr), patch(
            "football.cli.time.perf_counter", side_effect=[10.0, 10.5, 11.0, 11.5]
        ):
            progress = _terminal_progress("dixon-coles")
            progress(0, 2, "2024-08-01", "fitting")
            progress(1, 2, "2024-08-08", "complete")
            progress(2, 2, "2024-08-15", "complete")

        output = stderr.getvalue()
        self.assertIn("dixon-coles", output)
        self.assertIn("50.0%", output)
        self.assertIn("2024-08-08", output)
        self.assertTrue(output.endswith("\n"))


if __name__ == "__main__":
    unittest.main()
