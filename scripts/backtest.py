"""Run a chronological backtest of the Poisson model."""
import argparse
import sqlite3

import pandas as pd

from football.backtest import backtest, summarize
from football.models.poisson import PoissonModel, promoted_flags
from football.report import write_html_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-date", help="first date to include in the test set (YYYY-MM-DD)")
    parser.add_argument("--database", default="data/football.db")
    parser.add_argument(
        "--report",
        help="write a standalone HTML report with heatmaps for the latest 12 months of predictions",
    )
    args = parser.parse_args()

    with sqlite3.connect(args.database) as con:
        matches = pd.read_sql("SELECT * FROM matches", con)

    promoted = promoted_flags(matches)

    def prediction_options(model, match, as_of):
        return {
            "promoted_home": promoted.get((match.season, match.home_team), False),
            "promoted_away": promoted.get((match.season, match.away_team), False),
        }

    results = backtest(
        lambda: PoissonModel(ridge=0.5, window_months=12),
        matches,
        from_date=args.from_date,
        prediction_options=prediction_options,
    )
    print(summarize(results))
    if args.report:
        report_path = write_html_report(results, args.report)
        print(f"HTML report: {report_path}")


if __name__ == "__main__":
    main()
