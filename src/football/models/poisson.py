"""Goals-only independent Poisson model, built on the ScoreModel contract."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson
import pandas as pd

from football.models.base import MAX_GOALS, ScoreModel, check_matrix


def poisson_matrix(lam_home, lam_away, max_goals=MAX_GOALS):
    """Turn two expected-goal figures into a scoreline probability matrix."""
    goals = np.arange(max_goals + 1)
    return np.outer(poisson.pmf(goals, lam_home), poisson.pmf(goals, lam_away))


def promoted_flags(history):
    """Return {(season, team): True} for teams that appear in a season
    but not in the season before it. The first season in the history
    has no previous season to compare with, so nothing is flagged there."""
    flags = {}
    prev = set()
    for season in sorted(history["season"].unique()):
        rows = history[history["season"] == season]
        teams = set(rows["home_team"]) | set(rows["away_team"])
        if prev:
            for team in teams - prev:
                flags[(season, team)] = True
        prev = teams
    return flags


class PoissonModel(ScoreModel):
    def __init__(self, ridge=0.5, window_months=None, promo_gap=3):
        self.ridge = ridge
        self.window_months = window_months
        self.promo_gap = promo_gap
        self.teams = []
        self.index = {}
        self.promoted = {}
        self.home_adv = 0.0
        self.att = np.array([])
        self.dfn = np.array([])
        self.promo_att = 0.0
        self.promo_def = 0.0

    def fit(self, history, as_of):
        history = history.sort_values("match_date").reset_index(drop=True)

        if self.window_months is not None:
            dates = pd.to_datetime(history["match_date"])
            cutoff = pd.Timestamp(as_of) - pd.DateOffset(months=self.window_months)
            keep = (dates > cutoff) & (dates < pd.Timestamp(as_of))
            history = history[keep].reset_index(drop=True)

        games = pd.concat([history["home_team"], history["away_team"]]).value_counts()
        limit = games.max() - self.promo_gap
        self.promoted = {t: games[t] < limit for t in self.teams}

        self.teams = sorted(set(history["home_team"]) | set(history["away_team"]))
        self.index = {t: i for i, t in enumerate(self.teams)}
        n = len(self.teams)

        hi = history["home_team"].map(self.index).to_numpy()
        ai = history["away_team"].map(self.index).to_numpy()
        hp = np.array([self.promoted.get(t, False) for t in history["home_team"]], dtype=float)
        ap = np.array([self.promoted.get(t, False) for t in history["away_team"]], dtype=float)
        hg = history["home_goals"].to_numpy(dtype=float)
        ag = history["away_goals"].to_numpy(dtype=float)

        def unpack(p):
            return p[0], p[1:1 + n], p[1 + n:1 + 2 * n], p[1 + 2 * n], p[2 + 2 * n]

        def neg_loglik(p):
            h_adv, att, dfn, pa, pd = unpack(p)
            lam_h = np.exp(h_adv + att[hi] + pa * hp + dfn[ai] + pd * ap)
            lam_a = np.exp(att[ai] + pa * ap + dfn[hi] + pd * hp)
            ll = hg * np.log(lam_h) - lam_h + ag * np.log(lam_a) - lam_a
            penalty = self.ridge * (np.sum(att ** 2) + np.sum(dfn ** 2))
            return -ll.sum() + penalty

        p0 = np.zeros(3 + 2 * n)
        result = minimize(neg_loglik, p0, method="L-BFGS-B")
        if not result.success:
            raise RuntimeError(f"Poisson fit did not converge: {result.message}")

        self.home_adv, self.att, self.dfn, self.promo_att, self.promo_def = unpack(result.x)

    def _strengths(self, team, promoted):
        if team in self.index:
            i = self.index[team]
            return self.att[i], self.dfn[i]
        if promoted:
            return 0.0, 0.0  # never seen before: start at league average
        raise KeyError(
            f"{team!r} is not in the training data. Check the name, or pass "
            f"promoted=True if the team is newly promoted."
        )

    def predict_matrix(self, home_team, away_team, promoted_home=False, promoted_away=False):
        att_h, dfn_h = self._strengths(home_team, promoted_home)
        att_a, dfn_a = self._strengths(away_team, promoted_away)
        ph, pa_flag = float(promoted_home), float(promoted_away)

        lam_home = np.exp(self.home_adv + att_h + self.promo_att * ph
                          + dfn_a + self.promo_def * pa_flag)
        lam_away = np.exp(att_a + self.promo_att * pa_flag
                          + dfn_h + self.promo_def * ph)

        return check_matrix(poisson_matrix(lam_home, lam_away))