"""Dixon-Coles football score model with low-score correction and time decay."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logit
from scipy.stats import poisson

from football.models.base import MAX_GOALS, ScoreModel, check_matrix


DEFAULT_DECAY_RATE = 0.0065
HALF_WEEK_DAYS = 3.5


def exponential_time_weights(match_dates, as_of, decay_rate=DEFAULT_DECAY_RATE):
    """Weight matches by exp(-decay_rate * elapsed half-weeks)."""
    if not np.isfinite(decay_rate) or decay_rate < 0:
        raise ValueError("decay_rate must be a finite non-negative number")
    dates = pd.DatetimeIndex(pd.to_datetime(match_dates))
    elapsed_half_weeks = (
        (pd.Timestamp(as_of) - dates).total_seconds() / (HALF_WEEK_DAYS * 86400)
    )
    return np.exp(-decay_rate * np.asarray(elapsed_half_weeks))


def dixon_coles_tau(home_goals, away_goals, lam_home, lam_away, rho):
    """Return the Dixon-Coles low-score adjustment for scorelines."""
    home_goals, away_goals, lam_home, lam_away = np.broadcast_arrays(
        home_goals, away_goals, lam_home, lam_away
    )
    tau = np.ones(home_goals.shape, dtype=float)
    tau[(home_goals == 0) & (away_goals == 0)] = (
        1 - lam_home[(home_goals == 0) & (away_goals == 0)]
        * lam_away[(home_goals == 0) & (away_goals == 0)] * rho
    )
    tau[(home_goals == 0) & (away_goals == 1)] = (
        1 + lam_home[(home_goals == 0) & (away_goals == 1)] * rho
    )
    tau[(home_goals == 1) & (away_goals == 0)] = (
        1 + lam_away[(home_goals == 1) & (away_goals == 0)] * rho
    )
    tau[(home_goals == 1) & (away_goals == 1)] = 1 - rho
    return tau


def dixon_coles_matrix(lam_home, lam_away, rho, max_goals=MAX_GOALS):
    """Create an independent-Poisson matrix with the Dixon-Coles correction."""
    goals = np.arange(max_goals + 1)
    matrix = np.outer(
        poisson.pmf(goals, lam_home),
        poisson.pmf(goals, lam_away),
    )
    matrix *= dixon_coles_tau(
        goals[:, None],
        goals[None, :],
        lam_home,
        lam_away,
        rho,
    )
    return check_matrix(matrix)


class DixonColesModel(ScoreModel):
    """Weighted-likelihood attack/defence model described by Dixon and Coles.

    The decay rate is measured per half-week. Their selected value was 0.0065.
    """

    def __init__(self, decay_rate=DEFAULT_DECAY_RATE):
        if not np.isfinite(decay_rate) or decay_rate < 0:
            raise ValueError("decay_rate must be a finite non-negative number")
        self.decay_rate = float(decay_rate)
        self.teams = []
        self.index = {}
        self.attack = np.array([])
        self.defence = np.array([])
        self.home_advantage = 0.0
        self.rho = 0.0
        self.as_of = None
        self._warm_start = None

    def knows_team(self, team):
        return team in self.index

    def _unpack(self, parameters, team_count):
        home_advantage = parameters[0]
        attack = np.empty(team_count, dtype=float)
        attack[:-1] = parameters[1:team_count]
        attack[-1] = -attack[:-1].sum()
        defence = parameters[team_count:2 * team_count]
        raw_rho = parameters[-1]
        return home_advantage, attack, defence, raw_rho

    @staticmethod
    def _rho_bounds(home_rates, away_rates):
        maximum_rate = max(float(home_rates.max()), float(away_rates.max()))
        maximum_product = float((home_rates * away_rates).max())
        lower = -1.0 / maximum_rate
        upper = min(1.0, 1.0 / maximum_product)
        return lower, upper

    @staticmethod
    def _rho_bounds_from_parameters(home_advantage, attack, defence):
        attack_min, attack_max = float(attack.min()), float(attack.max())
        defence_min, defence_max = float(defence.min()), float(defence.max())
        log_rate_extremes = (
            home_advantage + attack_min + defence_min,
            home_advantage + attack_max + defence_max,
            attack_min + defence_min,
            attack_max + defence_max,
        )
        if any(abs(value) > 20 for value in log_rate_extremes):
            return None

        maximum_rate = float(np.exp(max(log_rate_extremes)))
        maximum_product = float(
            np.exp(home_advantage + 2 * np.max(attack + defence))
        )
        lower = -1.0 / maximum_rate
        upper = min(1.0, 1.0 / maximum_product)
        return lower, upper

    @staticmethod
    def _rates(home_advantage, attack, defence, home_indices, away_indices):
        log_home = home_advantage + attack[home_indices] + defence[away_indices]
        log_away = attack[away_indices] + defence[home_indices]
        if np.any(np.abs(log_home) > 20) or np.any(np.abs(log_away) > 20):
            return None, None
        return np.exp(log_home), np.exp(log_away)

    def warm_start_from(self, previous_model):
        if not isinstance(previous_model, DixonColesModel) or previous_model.as_of is None:
            return
        self._warm_start = (
            tuple(previous_model.teams),
            previous_model.home_advantage,
            previous_model.attack.copy(),
            previous_model.defence.copy(),
            previous_model.rho,
        )

    def fit(self, history, as_of):
        as_of = pd.Timestamp(as_of)
        history = history.copy()
        dates = pd.to_datetime(history["match_date"])
        history = history.loc[dates < as_of].copy()
        dates = dates.loc[history.index]
        if history.empty:
            raise ValueError(f"no matches before {as_of.date()} to fit the model")

        self.teams = sorted(set(history["home_team"]) | set(history["away_team"]))
        self.index = {team: index for index, team in enumerate(self.teams)}
        home_indices = history["home_team"].map(self.index).to_numpy(dtype=int)
        away_indices = history["away_team"].map(self.index).to_numpy(dtype=int)
        home_goals = history["home_goals"].to_numpy(dtype=float)
        away_goals = history["away_goals"].to_numpy(dtype=float)
        if (
            not np.isfinite(home_goals).all()
            or not np.isfinite(away_goals).all()
            or (home_goals < 0).any()
            or (away_goals < 0).any()
        ):
            raise ValueError("historical goals must be finite and non-negative")

        # Dixon and Coles measure elapsed time in half-weeks.
        weights = exponential_time_weights(dates, as_of, self.decay_rate)
        team_count = len(self.teams)
        average_home = max(float(np.average(home_goals, weights=weights)), 1e-6)
        average_away = max(float(np.average(away_goals, weights=weights)), 1e-6)

        def negative_log_likelihood(parameters):
            home_advantage, attack, defence, raw_rho = self._unpack(
                parameters, team_count
            )
            lam_home, lam_away = self._rates(
                home_advantage, attack, defence, home_indices, away_indices
            )
            if lam_home is None:
                return 1e100

            # Bound rho for every possible pairing without building a team-pair grid.
            bounds = self._rho_bounds_from_parameters(
                home_advantage,
                attack,
                defence,
            )
            if bounds is None:
                return 1e100
            lower, upper = bounds
            rho = lower + (upper - lower) * expit(raw_rho)

            tau = dixon_coles_tau(
                home_goals, away_goals, lam_home, lam_away, rho
            )
            if not np.isfinite(tau).all() or (tau <= 0).any():
                return 1e100
            log_likelihood = (
                home_goals * np.log(lam_home) - lam_home
                - gammaln(home_goals + 1)
                + away_goals * np.log(lam_away) - lam_away
                - gammaln(away_goals + 1)
                + np.log(tau)
            )
            return -float(np.dot(weights, log_likelihood))

        # Geometric-mean attack strength is fixed at one, as in the paper.
        initial = np.zeros(2 * team_count + 1, dtype=float)
        initial[0] = np.log(average_home / average_away)
        initial[team_count:2 * team_count] = np.log(average_away)
        cold_bounds = self._rho_bounds_from_parameters(
            initial[0], np.zeros(team_count), initial[team_count:2 * team_count]
        )
        if cold_bounds is None:
            raise RuntimeError("could not initialize Dixon-Coles rho bounds")
        lower, upper = cold_bounds
        initial[-1] = logit(-lower / (upper - lower))

        warm_start = self._warm_start
        self._warm_start = None
        if warm_start is not None:
            (
                previous_teams,
                previous_home_advantage,
                previous_attack,
                previous_defence,
                previous_rho,
            ) = warm_start
            previous_index = {
                team: index for index, team in enumerate(previous_teams)
            }
            attack = np.array([
                previous_attack[previous_index[team]] if team in previous_index else 0.0
                for team in self.teams
            ])
            attack -= attack.mean()
            defence = np.array([
                previous_defence[previous_index[team]]
                if team in previous_index else np.log(average_away)
                for team in self.teams
            ])
            warm_initial = initial.copy()
            warm_initial[0] = previous_home_advantage
            warm_initial[1:team_count] = attack[:-1]
            warm_initial[team_count:2 * team_count] = defence
            bounds = self._rho_bounds_from_parameters(
                warm_initial[0], attack, defence
            )
            if bounds is not None:
                lower, upper = bounds
                rho_fraction = (previous_rho - lower) / (upper - lower)
                rho_fraction = float(np.clip(rho_fraction, 1e-12, 1 - 1e-12))
                warm_initial[-1] = logit(rho_fraction)
                initial = warm_initial

        max_iterations = 3000
        result = minimize(
            negative_log_likelihood,
            initial,
            method="L-BFGS-B",
            options={
                "maxiter": max_iterations,
                "maxfun": (max_iterations + 1) * (initial.size + 1),
                "ftol": 1e-11,
            },
        )
        if not result.success or not np.isfinite(result.fun):
            raise RuntimeError(f"Dixon-Coles fit did not converge: {result.message}")

        self.home_advantage, self.attack, self.defence, raw_rho = self._unpack(
            result.x, team_count
        )
        bounds = self._rho_bounds_from_parameters(
            self.home_advantage,
            self.attack,
            self.defence,
        )
        if bounds is None:
            raise RuntimeError("could not compute Dixon-Coles rho bounds after fitting")
        lower, upper = bounds
        self.rho = float(lower + (upper - lower) * expit(raw_rho))
        self.as_of = as_of

    def predict_matrix(self, home_team, away_team, as_of=None):
        if self.as_of is None:
            raise RuntimeError("fit the model before requesting predictions")
        if as_of is not None and pd.Timestamp(as_of) != self.as_of:
            raise ValueError(
                f"model was fitted for {self.as_of.date()}, not {pd.Timestamp(as_of).date()}"
            )

        home_index = self.index.get(home_team)
        away_index = self.index.get(away_team)
        attack_home = self.attack[home_index] if home_index is not None else 0.0
        defence_home = self.defence[home_index] if home_index is not None else 0.0
        attack_away = self.attack[away_index] if away_index is not None else 0.0
        defence_away = self.defence[away_index] if away_index is not None else 0.0
        lam_home = float(np.exp(self.home_advantage + attack_home + defence_away))
        lam_away = float(np.exp(attack_away + defence_home))
        matrix = dixon_coles_matrix(lam_home, lam_away, self.rho)
        mass = float(matrix.sum())
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError("Dixon-Coles score matrix has no finite probability mass")
        return matrix
