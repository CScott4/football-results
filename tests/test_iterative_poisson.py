import numpy as np
import pandas as pd
import pytest

from football.backtest import backtest
from football import cli
from football.models.iterative_poisson import IterativePoissonModel


def _matches():
    return pd.DataFrame([
        ("2026-03-01", "2025/26", "A", "B", 2, 1),
        ("2026-04-01", "2025/26", "A", "C", 1, 0),
        ("2026-05-01", "2025/26", "B", "A", 0, 2),
        ("2026-06-01", "2025/26", "C", "A", 2, 2),
        ("2026-07-01", "2025/26", "D", "A", 4, 0),
    ], columns=[
        "match_date", "season", "home_team", "away_team", "home_goals", "away_goals",
    ])


def test_fit_uses_rolling_window_and_normalizes_attack_ratings():
    model = IterativePoissonModel(
        window_days=90, max_iterations=7, tolerance=0, damping=0.5
    )
    model.fit(_matches(), "2026-07-02")

    assert model.home_average == 2
    assert model.away_average == 4 / 3
    assert model.iterations == 7
    assert set(model.ratings["team"]) == {"A", "B", "C", "D"}
    assert np.exp(np.log(model.ratings["attack"]).mean()) == pytest.approx(1)
    matrix = model.predict_matrix("A", "B", "2026-07-02")
    assert matrix.shape == (11, 11)
    assert np.isfinite(matrix).all()


def test_default_iteration_converges_with_bounded_ratings():
    model = IterativePoissonModel(window_days=90)
    model.fit(_matches(), "2026-07-02")

    assert 0 < model.iterations < model.max_iterations
    assert np.isfinite(model.ratings[["attack", "defence"]].to_numpy()).all()
    assert model.ratings[["attack", "defence"]].to_numpy().max() < 10


def test_promotion_effect_is_fitted_and_applied_to_predictions():
    rows = [
        ("2025-03-01", "2024/25", "A", "B", 1, 0),
        ("2025-03-02", "2024/25", "B", "C", 1, 1),
        ("2025-03-03", "2024/25", "C", "D", 2, 1),
        ("2025-03-04", "2024/25", "D", "A", 0, 1),
        ("2025-12-10", "2025/26", "P", "A", 2, 0),
        ("2025-12-17", "2025/26", "B", "P", 1, 1),
        ("2025-12-24", "2025/26", "P", "C", 1, 0),
        ("2026-01-02", "2025/26", "D", "P", 2, 2),
        ("2026-01-10", "2025/26", "P", "B", 0, 1),
        ("2026-01-18", "2025/26", "C", "P", 1, 3),
    ]
    history = pd.DataFrame(rows, columns=_matches().columns)
    model = IterativePoissonModel(window_days=90)
    model.fit(history, "2026-02-01")

    assert model.promoted[("2025/26", "P")]
    assert model.promo_attack != pytest.approx(1)
    assert model.promo_defence != pytest.approx(1)
    with_promotion = model.predict_matrix(
        "P", "A", "2026-02-01", promoted_home=True
    )
    without_promotion = model.predict_matrix("P", "A", "2026-02-01")
    assert not np.allclose(with_promotion, without_promotion)


def test_backtest_skips_dates_when_window_has_no_matches_then_resumes():
    history = pd.DataFrame([
        ("1993-08-14", "1993/94", "A", "B", 1, 0),
        ("1994-08-01", "1994/95", "A", "B", 1, 1),
        ("1994-08-20", "1994/95", "B", "A", 0, 1),
    ], columns=_matches().columns)
    events = []

    results = backtest(
        lambda: IterativePoissonModel(window_days=90),
        history,
        progress_callback=lambda completed, total, as_of, status: events.append(
            (pd.Timestamp(as_of), status)
        ),
    )

    assert list(pd.to_datetime(results["match_date"])) == [
        pd.Timestamp("1994-08-20")
    ]
    assert (
        pd.Timestamp("1994-08-01"),
        "skipped: no eligible training data",
    ) in events


def test_ratings_command_lists_each_team(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_read_matches", lambda _database: _matches())

    cli.main([
        "ratings",
        "--date", "2026-07-02",
        "--model-option", "window_days=90",
        "--model-option", "max_iterations=3",
        "--model-option", "tolerance=0",
    ])

    output = capsys.readouterr().out
    assert "iterative-poisson team ratings | 2026-07-02 | 90-day window" in output
    for team in ("A", "B", "C", "D"):
        assert any(line.split()[:1] == [team] for line in output.splitlines())
