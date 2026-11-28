CREATE TABLE IF NOT EXISTS matches (
    match_id     INTEGER PRIMARY KEY,
    season       TEXT    NOT NULL,
    match_date   TEXT    NOT NULL,
    home_team    TEXT    NOT NULL,
    away_team    TEXT    NOT NULL,
    home_goals   INTEGER NOT NULL,
    away_goals   INTEGER NOT NULL,
    source       TEXT    NOT NULL,
    UNIQUE (match_date, home_team, away_team)
);

CREATE TABLE IF NOT EXISTS match_shots (
    match_id          INTEGER PRIMARY KEY REFERENCES matches(match_id),
    home_shots        INTEGER,
    away_shots        INTEGER,
    home_shots_on_target INTEGER,
    away_shots_on_target INTEGER,
    source            TEXT    NOT NULL
);