import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from football.models.dixon_coles import (
    DEFAULT_DECAY_RATE,
    DixonColesModel,
    dixon_coles_matrix,
    dixon_coles_tau,
    exponential_time_weights,
)


class DixonColesTests(unittest.TestCase):
    def setUp(self):
        self.history = pd.DataFrame([
            ("2023-08-01", "A", "B", 2, 0),
            ("2023-08-08", "B", "A", 0, 0),
            ("2023-08-15", "A", "C", 1, 1),
            ("2023-08-22", "C", "B", 0, 2),
            ("2023-08-29", "B", "A", 1, 0),
            ("2023-09-05", "C", "A", 2, 1),
        ], columns=[
            "match_date", "home_team", "away_team", "home_goals", "away_goals"
        ])

    def test_tau_adjusts_only_the_four_low_scorelines(self):
        tau = dixon_coles_tau(
            np.array([0, 0, 1, 1, 2]),
            np.array([0, 1, 0, 1, 0]),
            1.5,
            1.2,
            -0.1,
        )
        np.testing.assert_allclose(tau, [1.18, 0.85, 0.88, 1.1, 1.0])

    def test_low_score_correction_preserves_both_poisson_marginals(self):
        lam_home, lam_away, rho = 1.4, 0.9, -0.08
        matrix = dixon_coles_matrix(lam_home, lam_away, rho)
        goals = np.arange(matrix.shape[0])
        np.testing.assert_allclose(
            matrix.sum(axis=1),
            poisson.pmf(goals, lam_home) * poisson.cdf(goals[-1], lam_away),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            matrix.sum(axis=0),
            poisson.pmf(goals, lam_away) * poisson.cdf(goals[-1], lam_home),
            atol=1e-12,
        )

    def test_time_weights_use_half_week_units_and_paper_default(self):
        self.assertEqual(DEFAULT_DECAY_RATE, 0.0065)
        weights = exponential_time_weights(
            pd.DatetimeIndex([
                pd.Timestamp("2024-01-03"),
                pd.Timestamp("2024-01-06 12:00"),
            ]),
            "2024-01-10",
        )
        np.testing.assert_allclose(weights, [np.exp(-0.013), np.exp(-0.0065)])

    def test_fit_is_date_safe_and_predicts_valid_matrix(self):
        as_of = pd.Timestamp("2023-09-01")
        model = DixonColesModel()
        model.fit(self.history, as_of)

        expected = DixonColesModel()
        expected.fit(self.history.iloc[:5], as_of)
        self.assertEqual(model.teams, expected.teams)
        np.testing.assert_allclose(model.attack, expected.attack)
        self.assertAlmostEqual(model.attack.sum(), 0.0, places=8)
        self.assertLess(model.rho, 1.0)
        self.assertGreater(model.rho, -1.0)

        matrix = model.predict_matrix("A", "B", as_of)
        self.assertEqual(matrix.shape, (11, 11))
        self.assertGreater(matrix.sum(), 0)
        self.assertLessEqual(matrix.sum(), 1 + 1e-9)
        with self.assertRaises(ValueError):
            model.predict_matrix("A", "B", "2023-09-02")

    def test_optimizer_function_budget_scales_with_parameter_count(self):
        model = DixonColesModel()
        with patch(
            "football.models.dixon_coles.minimize", wraps=minimize
        ) as optimizer:
            model.fit(self.history, "2023-09-01")

        options = optimizer.call_args.kwargs["options"]
        parameter_count = 2 * len(model.teams) + 1
        self.assertGreaterEqual(
            options["maxfun"],
            options["maxiter"] * (parameter_count + 1),
        )


if __name__ == "__main__":
    unittest.main()
