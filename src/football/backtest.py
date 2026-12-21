"""Chronological backtesting helpers for scoreline probability models."""
import json

import numpy as np
import pandas as pd

from football.models.base import (
    MAX_GOALS,
    ScoreModel,
    actual_outcome,
    check_matrix,
    outcome_probs,
)


def backtest(
    model_factory,
    matches,
    from_date=None,
    prediction_options=None,
    top_n_scorelines=3,
    progress_callback=None,
    refit_months=None,
):
    """Fit models chronologically and score each prediction date.

    ``model_factory`` must return a new ``ScoreModel`` instance. Fixtures on
    the same date are predicted from the same pre-match history. By default,
    the model is refit before each prediction date. When ``refit_months`` is
    set, one fit is shared by dates in each calendar-month interval and is
    trained only on matches before its first prediction date. An optional
    ``prediction_options`` callback can supply model-specific prediction
    keywords for a fixture. Scores are evaluated conditional on the scoreline
    matrix's represented goal range. The full normalized matrix and the most
    likely scorelines are included in each result row. The optional
    ``progress_callback`` receives ``(completed_dates, total_dates, date,
    status)`` before and after each prediction date. Each new model is offered
    the previous fitted model through ``warm_start_from``.
    """
    if not isinstance(top_n_scorelines, (int, np.integer)) or top_n_scorelines < 1:
        raise ValueError("top_n_scorelines must be a positive integer")
    if refit_months is not None and (
        not isinstance(refit_months, (int, np.integer)) or refit_months < 1
    ):
        raise ValueError("refit_months must be a positive integer or None")

    required = {
        "match_date", "season", "home_team", "away_team", "home_goals", "away_goals"
    }
    missing = required.difference(matches.columns)
    if missing:
        raise ValueError(f"matches is missing required columns: {', '.join(sorted(missing))}")

    data = matches.copy()
    data["match_date"] = pd.to_datetime(data["match_date"])
    if from_date is not None:
        data = data.loc[data["match_date"] >= pd.Timestamp(from_date)]

    results = []
    prediction_dates = sorted(data["match_date"].unique())
    total_dates = len(prediction_dates)
    previous_model = None
    model = None
    fit_as_of = None
    fit_period = None
    for date_index, as_of in enumerate(prediction_dates):
        prediction_date = pd.Timestamp(as_of)
        period = (
            (prediction_date.year * 12 + prediction_date.month - 1) // refit_months
            if refit_months is not None else None
        )
        should_refit = model is None or refit_months is None or period != fit_period
        if progress_callback:
            progress_callback(
                date_index,
                total_dates,
                as_of,
                "fitting" if should_refit else "reusing fit",
            )
        test_matches = data.loc[data["match_date"] == as_of]
        if should_refit:
            history = matches.loc[
                pd.to_datetime(matches["match_date"]) < as_of
            ].copy()
            if history.empty:
                if progress_callback:
                    progress_callback(
                        date_index + 1, total_dates, as_of, "skipped: no history"
                    )
                continue

            model = model_factory()
            if not isinstance(model, ScoreModel):
                raise TypeError("model_factory must return a ScoreModel")
            if not model.has_training_data(history, as_of):
                model = None
                if progress_callback:
                    progress_callback(
                        date_index + 1,
                        total_dates,
                        as_of,
                        "skipped: no eligible training data",
                    )
                continue
            if previous_model is not None:
                model.warm_start_from(previous_model)
            model.fit(history, as_of)
            previous_model = model
            fit_as_of = as_of
            fit_period = period

        for match in test_matches.itertuples(index=False):
            options = prediction_options(model, match, as_of) if prediction_options else {}
            matrix = check_matrix(
                model.predict_matrix(
                    match.home_team, match.away_team, fit_as_of, **options
                )
            )
            matrix_mass = float(matrix.sum())
            if not np.isfinite(matrix_mass) or matrix_mass <= 0:
                raise ValueError("model returned a matrix with no finite probability mass")
            matrix = matrix / matrix_mass
            home_win, draw, away_win = outcome_probs(matrix)
            goals = np.arange(matrix.shape[0])
            home_goal_probs = matrix.sum(axis=1)
            away_goal_probs = matrix.sum(axis=0)
            positive_indices = np.flatnonzero(matrix)
            top_indices = positive_indices[
                np.argsort(matrix.flat[positive_indices])[::-1][:top_n_scorelines]
            ]
            top_scorelines = [
                {
                    "home_goals": int(index // matrix.shape[1]),
                    "away_goals": int(index % matrix.shape[1]),
                    "probability": float(matrix.flat[index]),
                }
                for index in top_indices
            ]
            home_goals, away_goals = int(match.home_goals), int(match.away_goals)
            scoreline_probability = (
                float(matrix[home_goals, away_goals])
                if 0 <= home_goals <= MAX_GOALS and 0 <= away_goals <= MAX_GOALS
                else 0.0
            )
            outcome = actual_outcome(home_goals, away_goals)
            target = {"H": (1.0, 0.0, 0.0), "D": (0.0, 1.0, 0.0), "A": (0.0, 0.0, 1.0)}[outcome]
            brier = sum(
                (predicted - observed) ** 2
                for predicted, observed in zip((home_win, draw, away_win), target)
            )
            results.append({
                "match_date": as_of,
                "season": match.season,
                "home_team": match.home_team,
                "away_team": match.away_team,
                "home_goals": home_goals,
                "away_goals": away_goals,
                "outcome": outcome,
                "home_win_probability": home_win,
                "draw_probability": draw,
                "away_win_probability": away_win,
                "home_expected_goals": float(np.dot(goals, home_goal_probs)),
                "away_expected_goals": float(np.dot(goals, away_goal_probs)),
                "top_scorelines": json.dumps(top_scorelines),
                "score_probability_matrix": json.dumps(matrix.tolist()),
                "scoreline_probability": scoreline_probability,
                "scoreline_log_loss": -np.log(max(scoreline_probability, 1e-15)),
                "outcome_brier_score": brier,
            })

        if progress_callback:
            progress_callback(date_index + 1, total_dates, as_of, "complete")

    return pd.DataFrame(results)


def summarize(results):
    """Return match count and mean scoreline log loss / 1X2 Brier score."""
    if results.empty:
        raise ValueError("no matches were available to backtest")
    return {
        "matches": len(results),
        "scoreline_log_loss": float(results["scoreline_log_loss"].mean()),
        "outcome_brier_score": float(results["outcome_brier_score"].mean()),
    }
