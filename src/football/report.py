"""HTML reports for inspecting scoreline probability predictions."""
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd


def write_html_report(results, output_path):
    """Write a standalone HTML report for the latest 12 months of predictions."""
    if results.empty:
        raise ValueError("cannot create a report with no backtest results")

    prediction_dates = pd.to_datetime(results["match_date"])
    latest_date = prediction_dates.max()
    if pd.isna(latest_date):
        raise ValueError("backtest results have no valid prediction dates")
    cutoff = latest_date - pd.DateOffset(years=1)
    results = results.loc[prediction_dates >= cutoff]

    sections = []
    for row in results.itertuples(index=False):
        matrix = np.asarray(json.loads(row.score_probability_matrix), dtype=float)
        top_scorelines = json.loads(row.top_scorelines)
        home, away = html.escape(str(row.home_team)), html.escape(str(row.away_team))
        date = html.escape(str(row.match_date)[:10])
        season = html.escape(str(row.season))
        score = f"{int(row.home_goals)}-{int(row.away_goals)}"
        top = ", ".join(
            f"{item['home_goals']}-{item['away_goals']} "
            f"({item['probability']:.1%})"
            for item in top_scorelines
        )
        maximum = float(matrix.max())
        heatmap_rows = []
        for home_goals, probabilities in enumerate(matrix):
            cells = [
                f'<td style="background-color:{_cell_color(probability, maximum)}">'
                f"{probability:.1%}</td>"
                for probability in probabilities
            ]
            heatmap_rows.append(
                f"<tr><th scope=\"row\">{home_goals}</th>{''.join(cells)}</tr>"
            )
        column_headers = "".join(
            f"<th scope=\"col\">{away_goals}</th>"
            for away_goals in range(matrix.shape[1])
        )
        sections.append(f"""
        <section class="match">
          <h2>{home} vs {away} <small>{date} | {season}</small></h2>
          <p><strong>Actual result:</strong> {score}
             &nbsp; <strong>Expected goals:</strong>
             {float(row.home_expected_goals):.2f} - {float(row.away_expected_goals):.2f}</p>
          <p><strong>Home win:</strong> {float(row.home_win_probability):.1%}
             &nbsp; <strong>Draw:</strong> {float(row.draw_probability):.1%}
             &nbsp; <strong>Away win:</strong> {float(row.away_win_probability):.1%}</p>
          <p><strong>Top scorelines:</strong> {html.escape(top)}</p>
          <p class="axis-label">Home goals ↓ &nbsp; | &nbsp; Away goals →</p>
          <div class="table-wrap">
            <table class="heatmap" aria-label="Scoreline probabilities for {home} versus {away}">
              <thead><tr><th scope="col">H\\A</th>{column_headers}</tr></thead>
              <tbody>{''.join(heatmap_rows)}</tbody>
            </table>
          </div>
        </section>""")

    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Football model backtest report</title>
  <style>
    body {{ color: #24292f; font: 15px/1.5 system-ui, sans-serif; margin: 2rem auto; max-width: 1100px; padding: 0 1rem; }}
    h1 {{ margin-bottom: .25rem; }}
    .match {{ border-top: 1px solid #d0d7de; margin-top: 2rem; padding-top: 1rem; }}
    h2 small {{ color: #57606a; font-size: .75em; font-weight: normal; }}
    .axis-label {{ color: #57606a; font-size: .85rem; margin-bottom: .25rem; }}
    .table-wrap {{ overflow-x: auto; }}
    .heatmap {{ border-collapse: collapse; font-variant-numeric: tabular-nums; }}
    .heatmap th, .heatmap td {{ border: 1px solid #d0d7de; min-width: 3.2rem; padding: .35rem; text-align: center; }}
    .heatmap th {{ background: #f6f8fa; }}
    .heatmap tbody th {{ position: sticky; left: 0; }}
  </style>
</head>
<body>
  <h1>Football model backtest report</h1>
  <p>{len(results)} matches from {cutoff:%Y-%m-%d} through {latest_date:%Y-%m-%d}. Predictions are normalized over the score range represented in each matrix.</p>
  {''.join(sections)}
</body>
</html>
"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")
    return path


def _cell_color(probability, maximum):
    intensity = probability / maximum if maximum > 0 else 0
    green = round(255 - intensity * 65)
    return f"rgb(255, {green}, 255)"
