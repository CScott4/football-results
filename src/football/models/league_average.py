"""Simple league scoring-rate baseline model."""
import pandas as pd

from football.models.base import MAX_GOALS, ScoreModel, check_matrix
from football.models.poisson import poisson_matrix


class LeagueAverageModel(ScoreModel):
    """Predict every fixture from the pre-date league home/away goal rates."""

    def __init__(self):
        self.teams = set()
        self.home_goals = None
        self.away_goals = None
        self.as_of = None

    def fit(self, history, as_of):
        as_of = pd.Timestamp(as_of)
        history = history.loc[pd.to_datetime(history["match_date"]) < as_of]
        if history.empty:
            raise ValueError(f"no matches before {as_of.date()} to fit the model")
        self.teams = set(history["home_team"]) | set(history["away_team"])
        self.home_goals = float(history["home_goals"].mean())
        self.away_goals = float(history["away_goals"].mean())
        self.as_of = as_of

    def knows_team(self, team):
        return team in self.teams

    def predict_matrix(self, home_team, away_team, as_of=None):
        if self.as_of is None:
            raise RuntimeError("fit the model before requesting predictions")
        if as_of is not None and pd.Timestamp(as_of) != self.as_of:
            raise ValueError(
                f"model was fitted for {self.as_of.date()}, not {pd.Timestamp(as_of).date()}"
            )
        return check_matrix(poisson_matrix(self.home_goals, self.away_goals, MAX_GOALS))
