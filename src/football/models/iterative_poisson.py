"""Opponent-adjusted, rolling-window Poisson model."""
import numpy as np
import pandas as pd

from football.models.base import MAX_GOALS, ScoreModel, check_matrix
from football.models.poisson import poisson_matrix, promoted_flags


_MIN_RATING = 1e-12


class IterativePoissonModel(ScoreModel):
    """Estimate rolling team ratings with damped opponent adjustments."""

    def __init__(
        self,
        window_days=365,
        max_iterations=500,
        tolerance=1e-6,
        damping=0.5,
        prior_matches=5,
    ):
        if not isinstance(window_days, (int, np.integer)) or window_days < 1:
            raise ValueError("window_days must be a positive integer")
        if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        if (
            not isinstance(tolerance, (int, float, np.integer, np.floating))
            or not np.isfinite(tolerance)
            or tolerance < 0
        ):
            raise ValueError("tolerance must be a finite non-negative number")
        if (
            not isinstance(damping, (int, float, np.integer, np.floating))
            or not np.isfinite(damping)
            or not 0 < damping <= 1
        ):
            raise ValueError("damping must be greater than 0 and at most 1")
        if (
            not isinstance(prior_matches, (int, float, np.integer, np.floating))
            or not np.isfinite(prior_matches)
            or prior_matches < 0
        ):
            raise ValueError("prior_matches must be a finite non-negative number")

        self.window_days = int(window_days)
        self.max_iterations = int(max_iterations)
        self.tolerance = float(tolerance)
        self.damping = float(damping)
        self.prior_matches = float(prior_matches)
        self.teams = []
        self.index = {}
        self.promoted = {}
        self.as_of = None
        self.home_average = 0.0
        self.away_average = 0.0
        self.attack = np.array([])
        self.defence = np.array([])
        self.neutral_defence = 1.0
        self.promo_attack = 1.0
        self.promo_defence = 1.0
        self.iterations = 0

    def knows_team(self, team):
        return team in self.index

    def has_training_data(self, history, as_of):
        if history.empty:
            return False
        dates = pd.to_datetime(history["match_date"])
        cutoff = pd.Timestamp(as_of) - pd.Timedelta(days=self.window_days)
        return bool(((dates < pd.Timestamp(as_of)) & (dates >= cutoff)).any())

    @staticmethod
    def _normalize(attack, defence):
        scale = np.exp(np.mean(np.log(attack)))
        return attack / scale, defence * scale

    @staticmethod
    def _ratio(numerator, denominator):
        return np.maximum(numerator / denominator, _MIN_RATING)

    def fit(self, history, as_of):
        self.as_of = None
        self.iterations = 0
        as_of = pd.Timestamp(as_of)
        history = history.copy()
        dates = pd.to_datetime(history["match_date"])
        history = history.loc[dates < as_of].copy()
        history["_match_date"] = dates.loc[history.index]
        promotion_history = history

        cutoff = as_of - pd.Timedelta(days=self.window_days)
        history = history.loc[history["_match_date"] >= cutoff].copy()
        if history.empty:
            raise ValueError(
                f"no matches in the {self.window_days}-day window before {as_of.date()}"
            )

        required = {
            "season", "home_team", "away_team", "home_goals", "away_goals",
        }
        missing = required.difference(history.columns)
        if missing:
            raise ValueError(f"matches is missing required columns: {', '.join(sorted(missing))}")

        self.promoted = promoted_flags(promotion_history)
        self.teams = sorted(set(history["home_team"]) | set(history["away_team"]))
        self.index = {team: i for i, team in enumerate(self.teams)}
        team_count = len(self.teams)

        home_index = history["home_team"].map(self.index).to_numpy()
        away_index = history["away_team"].map(self.index).to_numpy()
        home_goals = history["home_goals"].to_numpy(dtype=float)
        away_goals = history["away_goals"].to_numpy(dtype=float)
        if (
            not np.isfinite(home_goals).all()
            or not np.isfinite(away_goals).all()
            or (home_goals < 0).any()
            or (away_goals < 0).any()
        ):
            raise ValueError("goals must be finite and non-negative")

        home_promoted = np.array([
            self.promoted.get((season, team), False)
            for season, team in zip(history["season"], history["home_team"])
        ], dtype=bool)
        away_promoted = np.array([
            self.promoted.get((season, team), False)
            for season, team in zip(history["season"], history["away_team"])
        ], dtype=bool)

        self.home_average = float(home_goals.mean())
        self.away_average = float(away_goals.mean())
        if self.home_average <= 0 or self.away_average <= 0:
            raise ValueError("home and away average goals must both be positive")

        home_games = np.bincount(home_index, minlength=team_count)
        away_games = np.bincount(away_index, minlength=team_count)
        scored = (
            np.bincount(home_index, weights=home_goals, minlength=team_count)
            + np.bincount(away_index, weights=away_goals, minlength=team_count)
        )
        conceded = (
            np.bincount(home_index, weights=away_goals, minlength=team_count)
            + np.bincount(away_index, weights=home_goals, minlength=team_count)
        )
        expected_scored = self.home_average * home_games + self.away_average * away_games
        expected_conceded = self.away_average * home_games + self.home_average * away_games
        games_played = home_games + away_games
        prior_scored = self.prior_matches * expected_scored / games_played
        prior_conceded = self.prior_matches * expected_conceded / games_played
        attack = self._ratio(scored + prior_scored, expected_scored + prior_scored)
        defence = self._ratio(
            conceded + prior_conceded, expected_conceded + prior_conceded
        )
        attack, defence = self._normalize(attack, defence)
        promo_attack = 1.0
        promo_defence = 1.0
        converged = False

        for iteration in range(1, self.max_iterations + 1):
            old_attack = attack
            old_defence = defence
            old_promo_attack = promo_attack
            old_promo_defence = promo_defence

            expected_home_without_attack = (
                self.home_average
                * defence[away_index]
                * np.power(promo_defence, away_promoted)
                * np.power(promo_attack, home_promoted)
            )
            expected_away_without_attack = (
                self.away_average
                * defence[home_index]
                * np.power(promo_defence, home_promoted)
                * np.power(promo_attack, away_promoted)
            )
            expected_home_without_promo_attack = (
                self.home_average
                * attack[home_index]
                * defence[away_index]
                * np.power(promo_defence, away_promoted)
            )
            expected_away_without_promo_attack = (
                self.away_average
                * attack[away_index]
                * defence[home_index]
                * np.power(promo_defence, home_promoted)
            )
            expected_scored = (
                np.bincount(home_index, weights=expected_home_without_attack, minlength=team_count)
                + np.bincount(away_index, weights=expected_away_without_attack, minlength=team_count)
            )
            next_attack = self._ratio(
                scored + prior_scored, expected_scored + prior_scored
            )

            expected_home_conceded_without_defence = (
                self.away_average
                * attack[away_index]
                * np.power(promo_attack, away_promoted)
                * np.power(promo_defence, home_promoted)
            )
            expected_away_conceded_without_defence = (
                self.home_average
                * attack[home_index]
                * np.power(promo_attack, home_promoted)
                * np.power(promo_defence, away_promoted)
            )
            expected_home_conceded_without_promo_defence = (
                self.away_average
                * attack[away_index]
                * defence[home_index]
                * np.power(promo_attack, away_promoted)
            )
            expected_away_conceded_without_promo_defence = (
                self.home_average
                * attack[home_index]
                * defence[away_index]
                * np.power(promo_attack, home_promoted)
            )
            expected_conceded = (
                np.bincount(
                    home_index,
                    weights=expected_home_conceded_without_defence,
                    minlength=team_count,
                )
                + np.bincount(
                    away_index,
                    weights=expected_away_conceded_without_defence,
                    minlength=team_count,
                )
            )
            next_defence = self._ratio(
                conceded + prior_conceded, expected_conceded + prior_conceded
            )

            promoted_scored = (
                float(home_goals[home_promoted].sum())
                + float(away_goals[away_promoted].sum())
            )
            expected_promoted_scored = (
                float(expected_home_without_promo_attack[home_promoted].sum())
                + float(expected_away_without_promo_attack[away_promoted].sum())
            )
            prior_promo_goals = (
                self.prior_matches
                * (self.home_average + self.away_average)
                / 2
            )
            next_promo_attack = (
                self._ratio(
                    promoted_scored + prior_promo_goals,
                    expected_promoted_scored + prior_promo_goals,
                )
                if expected_promoted_scored > 0 else promo_attack
            )

            promoted_conceded = (
                float(away_goals[home_promoted].sum())
                + float(home_goals[away_promoted].sum())
            )
            expected_promoted_conceded = (
                float(
                    expected_home_conceded_without_promo_defence[
                        home_promoted
                    ].sum()
                )
                + float(
                    expected_away_conceded_without_promo_defence[
                        away_promoted
                    ].sum()
                )
            )
            next_promo_defence = (
                self._ratio(
                    promoted_conceded + prior_promo_goals,
                    expected_promoted_conceded + prior_promo_goals,
                )
                if expected_promoted_conceded > 0 else promo_defence
            )

            damping = self.damping
            attack = np.exp(
                (1 - damping) * np.log(attack) + damping * np.log(next_attack)
            )
            defence = np.exp(
                (1 - damping) * np.log(defence) + damping * np.log(next_defence)
            )
            promo_attack = float(np.exp(
                (1 - damping) * np.log(promo_attack)
                + damping * np.log(next_promo_attack)
            ))
            promo_defence = float(np.exp(
                (1 - damping) * np.log(promo_defence)
                + damping * np.log(next_promo_defence)
            ))
            attack, defence = self._normalize(attack, defence)

            change = max(
                float(np.max(np.abs(np.log(attack) - np.log(old_attack)))),
                float(np.max(np.abs(np.log(defence) - np.log(old_defence)))),
                abs(np.log(promo_attack) - np.log(old_promo_attack)),
                abs(np.log(promo_defence) - np.log(old_promo_defence)),
            )
            self.iterations = iteration
            if self.tolerance > 0 and change <= self.tolerance:
                converged = True
                break

        if self.tolerance > 0 and not converged:
            raise RuntimeError(
                f"iterative Poisson ratings did not converge within "
                f"{self.max_iterations} iterations"
            )

        self.attack = attack
        self.defence = defence
        self.neutral_defence = float(np.exp(np.mean(np.log(defence))))
        self.promo_attack = promo_attack
        self.promo_defence = promo_defence
        self.as_of = as_of

    @property
    def ratings(self):
        if self.as_of is None:
            raise RuntimeError("fit the model before requesting ratings")
        return pd.DataFrame({
            "team": self.teams,
            "attack": self.attack.copy(),
            "defence": self.defence.copy(),
        })

    def _strengths(self, team):
        if team in self.index:
            index = self.index[team]
            return self.attack[index], self.defence[index]
        return 1.0, self.neutral_defence

    def predict_matrix(
        self, home_team, away_team, as_of=None, promoted_home=False, promoted_away=False
    ):
        if self.as_of is None:
            raise RuntimeError("fit the model before requesting predictions")
        if as_of is not None and pd.Timestamp(as_of) != self.as_of:
            raise ValueError(
                f"model was fitted for {self.as_of.date()}, not {pd.Timestamp(as_of).date()}"
            )

        attack_home, defence_home = self._strengths(home_team)
        attack_away, defence_away = self._strengths(away_team)
        promo_home = float(promoted_home)
        promo_away = float(promoted_away)
        expected_home = (
            self.home_average
            * attack_home
            * defence_away
            * self.promo_attack ** promo_home
            * self.promo_defence ** promo_away
        )
        expected_away = (
            self.away_average
            * attack_away
            * defence_home
            * self.promo_attack ** promo_away
            * self.promo_defence ** promo_home
        )
        return check_matrix(
            poisson_matrix(expected_home, expected_away, max_goals=MAX_GOALS)
        )
