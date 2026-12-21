# src/football/models/base.py
from abc import ABC, abstractmethod
import numpy as np

MAX_GOALS = 10  # the grid covers 0..10 goals for each side


class ScoreModel(ABC):
    """Any model that predicts a score probability matrix for a fixture."""

    def warm_start_from(self, previous_model):
        """Optionally use a prior date's fit to initialize this model's fit."""
        return None

    def has_training_data(self, history, as_of):
        """Whether history contains data this model can use for a fit."""
        return not history.empty

    @abstractmethod
    def fit(self, history, as_of):
        """Learn from matches played before as_of.

        history is a DataFrame of past matches. Models must ignore anything
        on or after as_of.
        """

    @abstractmethod
    def knows_team(self, team):
        """True if the fitted model has data for this team."""

    @abstractmethod
    def predict_matrix(self, home_team, away_team, as_of=None):
        """Return a (MAX_GOALS+1) x (MAX_GOALS+1) numpy array for a fixture.

        Element [i, j] is the probability that the home side scores i
        and the away side scores j. Entries must be non-negative. If as_of
        is supplied, the fitted model must have been trained for that date.
        """


def check_matrix(m):
    """Common sanity checks, applied to every model's output."""
    if m.shape != (MAX_GOALS + 1, MAX_GOALS + 1):
        raise ValueError(f"expected {MAX_GOALS + 1}x{MAX_GOALS + 1}, got {m.shape}")
    if (m < 0).any():
        raise ValueError("negative probability in matrix")
    if m.sum() > 1 + 1e-9:
        raise ValueError(f"matrix sums to {m.sum():.4f}, above 1")
    return m


def outcome_probs(m):
    """Derive home win, draw, away win from any valid matrix."""
    home = np.tril(m, k=-1).sum()   # home goals > away goals
    draw = np.trace(m)
    away = np.triu(m, k=1).sum()    # away goals > home goals
    return home, draw, away


def actual_outcome(home_goals, away_goals):
    """'H', 'D' or 'A' from the final score."""
    if home_goals > away_goals:
        return "H"
    if away_goals > home_goals:
        return "A"
    return "D"