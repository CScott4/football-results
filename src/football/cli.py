"""Command-line tools for model backtesting and fixture predictions."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from football.backtest import backtest, summarize
from football.models.base import check_matrix, outcome_probs
from football.registry import (
    MODEL_REGISTRY,
    create_model,
    get_model_definition,
    resolve_model_options,
)
from football.report import write_html_report


def _parse_model_option(value):
    if "=" not in value:
        raise argparse.ArgumentTypeError("model options must use KEY=VALUE")
    key, raw_value = value.split("=", 1)
    if not key.strip():
        raise argparse.ArgumentTypeError("model option key cannot be empty")
    try:
        parsed_value = json.loads(raw_value)
    except json.JSONDecodeError:
        parsed_value = raw_value
    return key.strip(), parsed_value


def _positive_int(value):
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def _model_options(items):
    options = {}
    for key, value in items:
        if key in options:
            raise ValueError(f"model option {key!r} was provided more than once")
        options[key] = value
    return options


def _add_database_argument(parser):
    parser.add_argument("--database", default="data/football.db", help="SQLite match database")


def _add_model_arguments(
    parser, default_model="poisson", model_option_example="window_months=12"
):
    parser.add_argument(
        "--model",
        default=default_model,
        help=f"registered model name (default: {default_model})",
    )
    parser.add_argument(
        "--model-option",
        action="append",
        type=_parse_model_option,
        default=[],
        metavar="KEY=VALUE",
        help=(
            "model setting; repeat as needed, e.g. "
            f"--model-option {model_option_example}"
        ),
    )


def _read_matches(database):
    with closing(sqlite3.connect(database)) as connection:
        matches = pd.read_sql_query("SELECT * FROM matches", connection)
    if matches.empty:
        raise ValueError(f"no match data found in {database!r}")
    return matches


def _prediction_options(definition, model, match, as_of):
    if definition.prediction_options is None:
        return {}
    return dict(definition.prediction_options(model, match, as_of))


def _safe_model_name(name):
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", name).strip("-").lower()


def _terminal_progress(label):
    if not sys.stderr.isatty():
        return None

    started = time.perf_counter()

    def update(completed, total, as_of, status):
        width = 24
        fraction = completed / total if total else 1.0
        filled = int(width * fraction)
        bar = "#" * filled + "-" * (width - filled)
        elapsed = time.perf_counter() - started
        date = pd.Timestamp(as_of).date()
        line = (
            f"\r{label:<14} [{bar}] {completed:>4}/{total:<4} "
            f"{fraction:>6.1%} | {date} | {status} | {elapsed:.1f}s"
        )
        sys.stderr.write(line)
        if completed == total and status != "fitting":
            sys.stderr.write("\n")
        sys.stderr.flush()

    return update


def _save_results(results, output_path, metadata, include_matrices=False):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exported = results.copy()
    if not include_matrices:
        exported = exported.drop(columns=["score_probability_matrix"], errors="ignore")
    exported.to_csv(path, index=False)
    metadata_path = path.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Results CSV: {path}")
    print(f"Run metadata: {metadata_path}")


def _run_metadata(command, models, options, matches, from_date=None, refit_months=None):
    dates = pd.to_datetime(matches["match_date"])
    return {
        "command": command,
        "models": models,
        "model_options": options,
        "from_date": from_date,
        "refit_months": refit_months,
        "source_match_count": len(matches),
        "source_date_range": {
            "first": str(dates.min().date()),
            "last": str(dates.max().date()),
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _run_backtest(name, options, matches, from_date, refit_months=None):
    definition = get_model_definition(name)
    results = backtest(
        lambda: create_model(name, options),
        matches,
        from_date=from_date,
        prediction_options=lambda model, match, as_of: _prediction_options(
            definition, model, match, as_of
        ),
        progress_callback=_terminal_progress(name),
        refit_months=refit_months,
    )
    results.insert(0, "model", name)
    return results


def _command_models(_args):
    for name in sorted(MODEL_REGISTRY):
        definition = MODEL_REGISTRY[name]
        print(f"{name:16} {definition.description}")


def _command_backtest(args):
    name = args.model.strip().lower()
    options = resolve_model_options(name, _model_options(args.model_option))
    matches = _read_matches(args.database)
    results = _run_backtest(
        name, options, matches, args.from_date, args.refit_months
    )
    print(summarize(results))

    if args.results:
        metadata = _run_metadata(
            "backtest",
            [name],
            options,
            matches,
            args.from_date,
            args.refit_months,
        )
        metadata["metrics"] = summarize(results)
        _save_results(results, args.results, metadata, args.include_matrices)
    if args.report:
        report_path = write_html_report(results, args.report)
        print(f"HTML report: {report_path}")


def _command_compare(args):
    names = [name.strip().lower() for name in args.models.split(",") if name.strip()]
    if not names:
        raise ValueError("provide at least one model with --models")
    if len(set(names)) != len(names):
        raise ValueError("--models contains a duplicate model name")
    explicit_options = _model_options(args.model_option)
    options_by_model = {
        name: resolve_model_options(name, explicit_options)
        for name in names
    }
    matches = _read_matches(args.database)

    all_results = []
    summary_rows = []
    for name in names:
        options = options_by_model[name]
        results = _run_backtest(
            name, options, matches, args.from_date, args.refit_months
        )
        metrics = summarize(results)
        summary_rows.append({"model": name, **metrics})
        all_results.append(results)
        if args.report_dir:
            report_path = Path(args.report_dir) / f"{_safe_model_name(name)}.html"
            write_html_report(results, report_path)
            print(f"{name} HTML report: {report_path}")

    comparison = pd.DataFrame(summary_rows)
    print(comparison.to_string(index=False))
    if args.results:
        combined_results = pd.concat(all_results, ignore_index=True)
        metadata = _run_metadata(
            "compare",
            names,
            options_by_model,
            matches,
            args.from_date,
            args.refit_months,
        )
        metadata["metrics"] = summary_rows
        _save_results(combined_results, args.results, metadata, args.include_matrices)
    if args.summary:
        summary_path = Path(args.summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(summary_path, index=False)
        print(f"Comparison summary CSV: {summary_path}")


def _command_predict(args):
    name = args.model.strip().lower()
    definition = get_model_definition(name)
    if (args.promoted_home or args.promoted_away) and name not in {
        "poisson", "iterative-poisson"
    }:
        raise ValueError(
            "--promoted-home and --promoted-away are only supported by "
            "poisson and iterative-poisson"
        )
    as_of = pd.Timestamp(args.date)
    if pd.isna(as_of):
        raise ValueError(f"invalid prediction date: {args.date!r}")
    matches = _read_matches(args.database)
    history = matches.loc[pd.to_datetime(matches["match_date"]) < as_of]
    if history.empty:
        raise ValueError(f"no matches before {as_of.date()} to fit the model")

    options = resolve_model_options(name, _model_options(args.model_option))
    model = create_model(name, options)
    model.fit(history, as_of)

    fixture = SimpleNamespace(
        home_team=args.home_team,
        away_team=args.away_team,
        season=args.season or "",
    )

    model_options = _prediction_options(definition, model, fixture, as_of)
    for key, enabled in (("promoted_home", args.promoted_home), ("promoted_away", args.promoted_away)):
        if enabled:
            model_options[key] = True
    matrix = check_matrix(
        model.predict_matrix(args.home_team, args.away_team, as_of, **model_options)
    )
    mass = float(matrix.sum())
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("model returned a matrix with no finite probability mass")
    matrix = matrix / mass
    home_win, draw, away_win = outcome_probs(matrix)
    goals = np.arange(matrix.shape[0])
    positive_indices = np.flatnonzero(matrix)
    top = positive_indices[np.argsort(matrix.flat[positive_indices])[::-1][:args.top]]

    print(f"{args.home_team} vs {args.away_team} | {as_of.date()} | {name}")
    print(
        "Expected goals: "
        f"{np.dot(goals, matrix.sum(axis=1)):.2f} - "
        f"{np.dot(goals, matrix.sum(axis=0)):.2f}"
    )
    print(f"Home win {home_win:.1%} | Draw {draw:.1%} | Away win {away_win:.1%}")
    print("Most likely scorelines:")
    for index in top:
        home_goals, away_goals = divmod(int(index), matrix.shape[1])
        probability = matrix.flat[index]
        if probability > 0:
            print(f"  {home_goals}-{away_goals}: {probability:.1%}")
    print("Probabilities are normalized over the scoreline matrix (0-10 goals per team).")


def _command_ratings(args):
    name = args.model.strip().lower()
    as_of = pd.Timestamp(args.date)
    if pd.isna(as_of):
        raise ValueError(f"invalid ratings date: {args.date!r}")

    matches = _read_matches(args.database)
    history = matches.loc[pd.to_datetime(matches["match_date"]) < as_of]
    if history.empty:
        raise ValueError(f"no matches before {as_of.date()} to fit the model")

    model = create_model(name, resolve_model_options(name, _model_options(args.model_option)))
    model.fit(history, as_of)
    ratings = getattr(model, "ratings", None)
    if not isinstance(ratings, pd.DataFrame):
        raise ValueError(f"model {name!r} does not expose team ratings")

    print(
        f"{name} team ratings | {as_of.date()} | "
        f"{model.window_days}-day window | {model.iterations} iterations"
    )
    print(
        ratings.to_string(
            index=False,
            formatters={"attack": "{:.3f}".format, "defence": "{:.3f}".format},
        )
    )


def build_parser():
    parser = argparse.ArgumentParser(
        prog="football",
        description="Backtest, compare, and use football score prediction models.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    models_parser = commands.add_parser("models", help="list available prediction models")
    models_parser.set_defaults(handler=_command_models)

    backtest_parser = commands.add_parser("backtest", help="backtest one model chronologically")
    _add_model_arguments(backtest_parser)
    _add_database_argument(backtest_parser)
    backtest_parser.add_argument("--from-date", help="first prediction date to include (YYYY-MM-DD)")
    backtest_parser.add_argument(
        "--refit-months",
        type=_positive_int,
        help="reuse each fit for this many calendar months (default: refit every match date)",
    )
    backtest_parser.add_argument("--report", help="write a recent-predictions HTML heatmap report")
    backtest_parser.add_argument("--results", help="save per-match prediction results as CSV")
    backtest_parser.add_argument(
        "--include-matrices",
        action="store_true",
        help="include full score-probability matrices in the results CSV",
    )
    backtest_parser.set_defaults(handler=_command_backtest)

    compare_parser = commands.add_parser("compare", help="compare models on the same fixtures")
    compare_parser.add_argument(
        "--models",
        required=True,
        help="comma-separated model names, e.g. poisson,dixon-coles",
    )
    compare_parser.add_argument(
        "--model-option",
        action="append",
        type=_parse_model_option,
        default=[],
        metavar="KEY=VALUE",
        help="model setting shared by selected models; repeat as needed",
    )
    _add_database_argument(compare_parser)
    compare_parser.add_argument("--from-date", help="first prediction date to include (YYYY-MM-DD)")
    compare_parser.add_argument(
        "--refit-months",
        type=_positive_int,
        help="reuse each fit for this many calendar months across all models",
    )
    compare_parser.add_argument("--results", help="save per-match results for all models as CSV")
    compare_parser.add_argument("--summary", help="save model metrics as a compact CSV")
    compare_parser.add_argument("--report-dir", help="write one recent-predictions HTML report per model")
    compare_parser.add_argument(
        "--include-matrices",
        action="store_true",
        help="include full score-probability matrices in the results CSV",
    )
    compare_parser.set_defaults(handler=_command_compare)

    predict_parser = commands.add_parser("predict", help="predict one fixture on a given date")
    _add_model_arguments(predict_parser)
    _add_database_argument(predict_parser)
    predict_parser.add_argument("--home-team", required=True, help="home team name")
    predict_parser.add_argument("--away-team", required=True, help="away team name")
    predict_parser.add_argument("--date", required=True, help="prediction date (YYYY-MM-DD)")
    predict_parser.add_argument("--season", help="season label, e.g. 2025/26")
    predict_parser.add_argument("--promoted-home", action="store_true", help="apply the promotion adjustment to the home team")
    predict_parser.add_argument("--promoted-away", action="store_true", help="apply the promotion adjustment to the away team")
    predict_parser.add_argument("--top", type=_positive_int, default=5, help="number of scorelines to display (default: 5)")
    predict_parser.set_defaults(handler=_command_predict)

    ratings_parser = commands.add_parser(
        "ratings", help="show every team's fitted attack and defence ratings"
    )
    _add_model_arguments(
        ratings_parser,
        default_model="iterative-poisson",
        model_option_example="window_days=90",
    )
    ratings_parser.add_argument("--date", required=True, help="ratings date (YYYY-MM-DD)")
    _add_database_argument(ratings_parser)
    ratings_parser.set_defaults(handler=_command_ratings)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (ValueError, KeyError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\n")


if __name__ == "__main__":
    main()
