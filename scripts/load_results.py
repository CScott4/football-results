"""Load Premier League results from the raw football-data.co.uk files into SQLite."""
import csv
import sqlite3
from datetime import datetime
from pathlib import Path

RAW_DIR = Path("data/raw")
DB_PATH = Path("data/football.db")
SCHEMA_PATH = Path("src/football/db/schema.sql")


def season_label(code):
    """'9394' -> '1993/94', '2627' -> '2026/27'."""
    start = int(code[:2])
    start += 1900 if start >= 90 else 2000
    return f"{start}/{code[2:]}"


def parse_date(text):
    """Files use dd/mm/yy in older seasons and dd/mm/yyyy in newer ones."""
    text = text.strip()
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            pass
    raise ValueError(f"Unrecognised date: {text!r}")


def read_file(path, code):
    """Return (rows, skipped, mismatches) for one season file."""
    rows, skipped, mismatches = [], 0, 0
    season = season_label(code)

    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            home = (r.get("HomeTeam") or "").strip()
            away = (r.get("AwayTeam") or "").strip()
            if not home:  # blank trailing lines in older files
                continue

            hg = (r.get("FTHG") or "").strip()
            ag = (r.get("FTAG") or "").strip()
            if not hg or not ag:  # unplayed or abandoned
                skipped += 1
                continue
            hg, ag = int(hg), int(ag)

            # Cross-check our calculated result against the file's own FTR column.
            ftr = (r.get("FTR") or "").strip()
            calculated = "H" if hg > ag else "A" if ag > hg else "D"
            if ftr and ftr != calculated:
                mismatches += 1

            rows.append((
                season,
                parse_date(r["Date"]),
                home,
                away,
                hg,
                ag,
                path.name,
            ))
    return rows, skipped, mismatches


def main():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA_PATH.read_text())

    total_rows = total_skipped = total_mismatches = 0
    for path in sorted(RAW_DIR.glob("E0_*.csv")):
        code = path.stem.split("_")[1]
        rows, skipped, mismatches = read_file(path, code)

        con.executemany(
            """INSERT INTO matches
               (season, match_date, home_team, away_team, home_goals, away_goals, source)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT (match_date, home_team, away_team) DO NOTHING""",
            rows,
        )
        con.commit()

        total_rows += len(rows)
        total_skipped += skipped
        total_mismatches += mismatches
        print(f"{season_label(code)}: {len(rows)} matches, "
              f"{skipped} skipped, {mismatches} result mismatches")

    count = con.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
    print(f"\nTotal rows read: {total_rows}")
    print(f"Total rows in database: {count}")
    print(f"Total skipped: {total_skipped}, total result mismatches: {total_mismatches}")
    con.close()


if __name__ == "__main__":
    main()