import unittest

import pandas as pd

from football.models.poisson import PoissonModel, promoted_flags


class PoissonModelTests(unittest.TestCase):
    def setUp(self):
        self.history = pd.DataFrame([
            ("2023/24", "2023-08-01", "A", "B", 1, 0),
            ("2023/24", "2023-08-08", "B", "A", 1, 1),
            ("2024/25", "2024-08-01", "A", "C", 2, 0),
            ("2024/25", "2024-08-08", "C", "A", 0, 1),
            ("2024/25", "2024-08-15", "B", "C", 1, 0),
        ], columns=[
            "season", "match_date", "home_team", "away_team", "home_goals", "away_goals"
        ])

    def test_fit_excludes_matches_on_or_after_as_of(self):
        as_of = pd.Timestamp("2024-08-10")
        model = PoissonModel()
        model.fit(self.history, as_of)
        expected = PoissonModel()
        expected.fit(self.history.iloc[:4], as_of)
        self.assertEqual(model.teams, expected.teams)
        self.assertEqual(model.as_of, as_of)
        self.assertAlmostEqual(model.home_adv, expected.home_adv)
        self.assertTrue(model.promoted[("2024/25", "C")])

    def test_prediction_enforces_fitted_date_and_accepts_unknown_team_as_average(self):
        model = PoissonModel()
        model.fit(self.history, "2024-08-10")
        matrix = model.predict_matrix("A", "Unseen", "2024-08-10")
        self.assertFalse(model.knows_team("Unseen"))
        self.assertGreater(matrix.sum(), 0)
        with self.assertRaises(ValueError):
            model.predict_matrix("A", "B", "2024-08-11")

    def test_promoted_flags_use_season_to_season_rosters(self):
        flags = promoted_flags(self.history)
        self.assertTrue(flags[("2024/25", "C")])
        self.assertNotIn(("2024/25", "A"), flags)

    def test_fit_requires_training_history(self):
        with self.assertRaises(ValueError):
            PoissonModel().fit(self.history, "2023-08-01")


if __name__ == "__main__":
    unittest.main()
