"""Load shot counts (HS, AS, HST, AST) from raw football-data.co.uk files into match_shots."""
import csv
import sqlite3
from datetime import datetime
from pathlib import Path

RAW_DIR = Path("data/raw")
DB_PATH = Path("data/football.db")
SCHEMA_PATH = Path("src/football/db/schema.sql")


def parse_date(text):
    """Files use dd/mm/yy in older seasons and dd/mm/yyyy in newer ones."""
    text = text.strip()
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            pass
    raise ValueError(f"Unrecognised date: {text!r}")


def to_int_or_none(text):
    text = (text or "").strip()
    return int(text) if text else None


def load_match_ids(con):
    """Map (date, home, away) to match_id, so shots can be linked to matches."""
    rows = con.execute(
        "SELECT match_id, match_date, home_team, away_team FROM matches"
    ).fetchall()
    return {(d, h, a): mid for mid, d, h, a in rows}


def read_file(path, match_ids):
    """Return (rows, no_shot_data, unmatched, inconsistent) for one season file."""
    rows, no_shot_data, unmatched, inconsistent = [], 0, 0, 0

    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            home = (r.get("HomeTeam") or "").strip()
            away = (r.get("AwayTeam") or "").strip()
            if not home:
                continue

            hs = to_int_or_none(r.get("HS"))
            as_ = to_int_or_none(r.get("AS"))
            hst = to_int_or_none(r.get("HST"))
            ast = to_int_or_none(r.get("AST"))
            
            # Shots on target can't exceed total shots. Where the source breaks
            # this, treat the on-target figure as unknown rather than guessing.
            if hst is not None and hs is not None and hst > hs:
                hst = None
            if ast is not None and as_ is not None and ast > as_:
                ast = None

            # Early seasons have no shot columns at all.
            if hs is None and as_ is None:
                no_shot_data += 1
                continue

            key = (parse_date(r["Date"]), home, away)
            match_id = match_ids.get(key)
            if match_id is None:
                unmatched += 1
                continue

            # Shots on target can't exceed total shots.
            if (hst is not None and hs is not None and hst > hs) or \
               (ast is not None and as_ is not None and ast > as_):
                inconsistent += 1

            rows.append((match_id, hs, as_, hst, ast, path.name))

    return rows, no_shot_data, unmatched, inconsistent


def main():
    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA_PATH.read_text())

    match_ids = load_match_ids(con)
    totals = {"rows": 0, "no_shot_data": 0, "unmatched": 0, "inconsistent": 0}

    for path in sorted(RAW_DIR.glob("E0_*.csv")):
        rows, no_shot, unmatched, inconsistent = read_file(path, match_ids)

        con.executemany(
            """INSERT INTO match_shots
               (match_id, home_shots, away_shots, home_shots_on_target,
                away_shots_on_target, source)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT (match_id) DO NOTHING""",
            rows,
        )
        con.commit()

        totals["rows"] += len(rows)
        totals["no_shot_data"] += no_shot
        totals["unmatched"] += unmatched
        totals["inconsistent"] += inconsistent
        print(f"{path.name}: {len(rows)} shot rows, {no_shot} without shot data, "
              f"{unmatched} unmatched, {inconsistent} inconsistent")

    count = con.execute("SELECT COUNT(*) FROM match_shots").fetchone()[0]
    print(f"\nShot rows read: {totals['rows']}")
    print(f"Shot rows in database: {count}")
    print(f"Without shot data: {totals['no_shot_data']}, "
          f"unmatched: {totals['unmatched']}, inconsistent: {totals['inconsistent']}")
    con.close()


if __name__ == "__main__":
    main()