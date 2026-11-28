# src/football/models/base.py
from abc import ABC, abstractmethod
import numpy as np

MAX_GOALS = 10  # the grid covers 0..10 goals for each side


class ScoreModel(ABC):
    """Any model that predicts a score probability matrix for a fixture."""

    @abstractmethod
    def fit(self, history):
        """Learn from matches played before the prediction date.

        history is a DataFrame of past matches, with at least the
        matches table columns plus whatever extra features the model uses.
        """

    @abstractmethod
    def predict_matrix(self, home_team, away_team, **features):
        """Return a (MAX_GOALS+1) x (MAX_GOALS+1) numpy array.

        Element [i, j] is the probability that the home side scores i
        and the away side scores j. Entries must be non-negative.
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