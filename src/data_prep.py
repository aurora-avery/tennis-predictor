"""Phase 2 - Data preparation.

raw atp_tennis.csv  ->  train.csv / test.csv / holdout.csv  (+ player snapshot)

Steps
1. Load and validate columns; inspect only what we need.
2. Define the target: player1_wins = 1 if Winner == Player_1 else 0.
3. Compute pre-match history features while names are still available.
4. Handle missing data: ranks/points stored as -1 (points before July 2005).
5. Drop leakage (Winner, Score, odds) and identity (names, tournament) columns.
6. Split chronologically into train / test / holdout.
"""
from __future__ import annotations

import pandas as pd

from . import config as C
from .features import add_history_features, build_long_history


def load_raw(path=C.RAW_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(C.RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")
    df["Date"] = pd.to_datetime(df["Date"])
    # Stable chronological order; original row order breaks ties within a day
    df = df.reset_index(drop=True).sort_values("Date", kind="stable").reset_index(drop=True)
    df["match_id"] = range(len(df))
    return df


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    # Keep only rows where the winner is one of the two players (drops bad rows)
    df = df[(df["Winner"] == df["Player_1"]) | (df["Winner"] == df["Player_2"])].copy()
    df[C.TARGET] = (df["Winner"] == df["Player_1"]).astype(int)
    return df


def drop_missing(df: pd.DataFrame) -> pd.DataFrame:
    """-1 looks like a number but means 'missing' -> drop those rows."""
    ok = (
        (df["Date"] >= C.POINTS_AVAILABLE_FROM)
        & (df["Rank_1"] > 0) & (df["Rank_2"] > 0)
        & (df["Pts_1"] >= 0) & (df["Pts_2"] >= 0)
        & df["Surface"].isin(C.SURFACES)
    )
    return df[ok].copy()


def split_by_time(df: pd.DataFrame):
    train = df[df["Date"] < C.TRAIN_END]
    test = df[(df["Date"] >= C.TRAIN_END) & (df["Date"] < C.TEST_END)]
    holdout = df[df["Date"] >= C.TEST_END]
    return train, test, holdout


def player_snapshot(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Latest known state of every player (for the app) + head-to-head table.

    Built from ALL matches (after the last one), which is exactly what we want
    for predicting a match that hasn't happened yet.
    """
    long = build_long_history(df)
    # Latest rank and points
    r = pd.concat([
        df[["Date", "Player_1", "Rank_1", "Pts_1"]].set_axis(["Date", "player", "rank", "pts"], axis=1),
        df[["Date", "Player_2", "Rank_2", "Pts_2"]].set_axis(["Date", "player", "rank", "pts"], axis=1),
    ]).sort_values("Date", kind="stable")
    latest = r.groupby("player").tail(1).set_index("player")

    agg = long.groupby("player").agg(matches=("won", "size"), wins=("won", "sum"))
    agg["form"] = long.groupby("player")["won"].apply(lambda s: s.tail(C.FORM_WINDOW).mean())
    surf = long.groupby(["player", "Surface"])["won"].agg(["sum", "size"]).unstack(fill_value=0)
    snap = latest.join(agg)
    for s in C.SURFACES:
        snap[f"{s.lower()}_wins"] = surf["sum"][s] if s in surf["sum"] else 0
        snap[f"{s.lower()}_matches"] = surf["size"][s] if s in surf["size"] else 0
    snap = snap.fillna(0).rename(columns={"Date": "last_match"}).reset_index()
    snap = snap.sort_values(["rank"]).reset_index(drop=True)

    h2h = long.groupby(["player", "opp"])["won"].sum().rename("wins").reset_index()
    return snap, h2h


def run(raw_path=C.RAW_CSV, out_dir=C.PROCESSED_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_raw(raw_path)
    df = add_target(raw)
    df = add_history_features(df)          # needs names + all earlier matches
    snap, h2h = player_snapshot(df)
    clean = drop_missing(df)
    clean = clean.drop(columns=C.LEAKAGE_COLUMNS + C.IDENTITY_COLUMNS)
    train, test, holdout = split_by_time(clean)

    train.to_csv(out_dir / "train.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    holdout.to_csv(out_dir / "holdout.csv", index=False)
    snap.to_csv(out_dir / "player_snapshot.csv", index=False)
    h2h.to_csv(out_dir / "h2h.csv", index=False)

    n = len(clean)
    summary = {
        "raw_rows": len(raw), "clean_rows": n,
        "date_range": [str(raw["Date"].min().date()), str(raw["Date"].max().date())],
        "train": len(train), "test": len(test), "holdout": len(holdout),
        "split_pct": [round(100 * len(x) / n, 1) for x in (train, test, holdout)],
        "player1_win_rate": round(float(clean[C.TARGET].mean()), 3),
    }
    return summary


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=2))
