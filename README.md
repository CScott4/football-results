# Premier League score predictions

Tools for developing Premier League scoreline models, comparing them with a
chronological backtest, and making date-aware fixture predictions.

## Setup

From the repository root, create an environment and install the project:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

Load match results if the local database does not exist yet:

```powershell
python scripts\discover_headers.py
python scripts\load_results.py
```

The CLI can be run as `football ...` after installation or as
`python -m football ...`.

## Common commands

```powershell
# See the registered models
football models

# Backtest one model; the report contains only the latest year of fixtures
football backtest --model poisson --from-date 2015-08-01 `
  --report reports\poisson.html --results results\poisson.csv

# Compare models on the same fixtures, with a summary and one report per model
football compare --models poisson,dixon-coles,league-average --from-date 2015-08-01 `
  --summary results\comparison.csv --results results\fixtures.csv `
  --report-dir reports

# Faster exploratory backtest: refit at the first fixture date of each month
football backtest --model dixon-coles --from-date 2015-08-01 `
  --refit-months 1 --report reports\dixon-coles.html

# Predict a fixture using only matches before the requested date
football predict --home-team Arsenal --away-team Chelsea --date 2026-12-10
```

See [CHEATSHEET.md](CHEATSHEET.md) for all options, model settings, output
details, the refit-cadence trade-off, and instructions for registering another
model. By default, models are refit for every prediction date.

The older `scripts\backtest.py` and `scripts\predict_fixture.py` entry points
remain as compatibility wrappers. New workflows should use the `football`
commands above.
