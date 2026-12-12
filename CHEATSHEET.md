# Football CLI cheatsheet

Run commands from the repository root. Install with `python -m pip install -e .`
to use `football`; alternatively prefix each command with `python -m football`.

## Commands

```powershell
football models
```

Lists registered models. The built-ins are:

- `poisson`: team attack/defence strengths, home advantage, promotion effects.
- `dixon-coles`: attack/defence strengths, a low-score dependence adjustment, and
  exponential weighting of older results (paper default decay rate `0.0065` per
  half-week).
- `league-average`: simple baseline using average home and away goals.

```powershell
football backtest --model poisson --from-date 2015-08-01 `
  --report reports\poisson.html --results results\poisson.csv
```

Fits before each match date, then predicts that date's fixtures. The report
contains the latest 12 months of predictions ending on the last prediction
date, while metrics and results cover the full selected test range.
During Dixon-Coles backtests, each date's fit is initialized from the preceding
date's fitted parameters; it still refits on that date's available history.

For a faster exploratory run, use `--refit-months 1`:

```powershell
football backtest --model dixon-coles --from-date 2015-08-01 `
  --refit-months 1 --report reports\dixon-coles.html
```

This fits on the first fixture date in each calendar month, using only matches
before that date, then reuses those parameters for the month's remaining
fixtures. This reduces fitting time but means later predictions that month use
older parameters. Omit the option for the exact per-date refit. The same option
on `compare` applies one shared cadence to every selected model.

```powershell
football compare --models poisson,dixon-coles,league-average --from-date 2015-08-01 `
  --summary results\comparison.csv --results results\fixtures.csv `
  --report-dir reports
```

Runs models against the same dates and fixtures and prints comparable
scoreline log loss and outcome Brier scores. The optional report directory
receives one recent-predictions HTML report per model.
In an interactive terminal, a progress bar advances by prediction date for
each model. Progress is written to stderr and is omitted when output is
redirected.

For both metrics, lower is better. Scoreline log loss evaluates the
probability assigned to the exact final score; outcome Brier score evaluates
the home-win/draw/away-win probabilities.

```powershell
football predict --home-team Arsenal --away-team Chelsea --date 2026-12-10
football predict --model league-average --home-team Arsenal --away-team Chelsea `
  --date 2026-12-10 --top 8
```

Trains only on matches before `--date` and displays expected goals,
home/draw/away probabilities, and the most likely scorelines.

## Options

- `--database PATH`: SQLite database (default `data/football.db`).
- `--from-date YYYY-MM-DD`: first backtest prediction date, inclusive.
- `--refit-months N`: reuse each fit for N calendar months instead of fitting
  for every prediction date; for example, `1` refits monthly. Defaults to exact
  per-date refitting.
- `--report PATH`: write one standalone HTML report, capped at the latest year.
- `--report-dir PATH`: in `compare`, write one HTML report per model.
- `--results PATH.csv`: export per-match results. A matching `.json` sidecar
  records models, options, date range, and run time. Full matrices are omitted
  from CSV by default to keep it manageable.
- `--include-matrices`: include full scoreline probability matrices in the
  results CSV; use this only when needed.
- `--summary PATH.csv`: in `compare`, export the compact model metrics table.
- `--model-option KEY=VALUE`: repeat to configure a model. Values are parsed as
  JSON when possible, so use `ridge=0.3`, `window_months=18`, or
  `window_months=null`. For Dixon-Coles, `decay_rate` is measured per half-week
  and defaults to the paper's selected `0.0065`. For example:

  ```powershell
  football backtest --model poisson --model-option ridge=0.3 `
    --model-option window_months=18 --from-date 2015-08-01

  football backtest --model dixon-coles --model-option decay_rate=0.0065 `
    --from-date 2015-08-01
  ```

- `iterative-poisson` fits opponent-adjusted ratings over a rolling window.
  Configure the window and iteration controls with `--model-option`, for
  example `window_days=90`, `max_iterations=100`, or `tolerance=0`. Ratings
  have a five-match neutral prior by default; change it with `prior_matches`.
- `football ratings --date YYYY-MM-DD` prints every team's attack and defence
  multipliers as of that date. It defaults to `iterative-poisson`; use
  `--model-option window_days=120` (or another value) to change its look-back
  period. The default window is 365 days; the output includes teams with games
  in that window. Ratings are normalized so the geometric mean attack
  multiplier is 1. Defence is a concession multiplier, so higher values
  increase the opponent's expected goals.

- `--season LABEL`: in `predict`, season label such as `2026/27`.
- `--promoted-home` / `--promoted-away`: apply the promotion adjustment for
  Poisson or iterative-Poisson when the fixture team is newly promoted.
- `--top N`: number of likely scorelines to display in `predict` (default 5).

Model probabilities are normalized over the model's represented scoreline
matrix (currently 0-10 goals per team). Backtests always train strictly before
the fixture date; fixtures on the same date share the same fitted model.
The Dixon-Coles decay setting uses the paper's reported value; re-estimating it
for this dataset would be a separate model-selection experiment.

## Adding a model

Implement `ScoreModel` in `src/football/models/`. Its `fit(history, as_of)`
must use only matches before `as_of`; `predict_matrix(home_team, away_team,
as_of)` returns the 11-by-11 scoreline probability matrix.

Then register it in `src/football/registry.py`:

```python
from football.models.my_model import MyModel


def _my_model_factory(options):
    return MyModel(**options)

register_model(
    "my-model",
    "Short description shown by `football models`.",
    _my_model_factory,
    default_options={"regularization": 0.1},
)
```

`default_options` are optional; they are shown in saved run metadata and can be
overridden with `--model-option regularization=0.2`. To supply model-specific
fixture inputs (as Poisson does for promotion adjustments), pass a
`prediction_options` callback to `register_model`. Model options are shared
across models in one `compare` command, so only pass options accepted by every
selected model. The callback receives the fitted model, a fixture record with
`home_team`, `away_team`, and `season` fields, and the prediction date; it
returns keyword arguments for `predict_matrix`.
