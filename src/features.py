"""Phase 3 - Feature engineering.

Two kinds of features:

1. History features (computed BEFORE names are dropped, strictly from matches
   played earlier - no leakage): recent form, surface win rate, head-to-head,
   experience.
2. Match features built from a cleaned row: rank/points gaps, encoded surface,
   round, series, best-of, indoor/outdoor.

The model sees each match from both sides (mirroring) so that the order of
Player 1 / Player 2 never matters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

# ---------------------------------------------------------------- history ---

def _smoothed_rate(wins, n, k=C.PRIOR_MATCHES):
    """Win rate shrunk toward 50% for players with few matches."""
    return (wins + 0.5 * k) / (n + k)


def build_long_history(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (match, player) with pre-match running statistics.

    `df` must be sorted chronologically and have a unique `match_id`.
    """
    p1 = pd.DataFrame({
        "match_id": df["match_id"], "Date": df["Date"], "Surface": df["Surface"],
        "player": df["Player_1"], "opp": df["Player_2"], "won": df[C.TARGET], "side": 1,
    })
    p2 = pd.DataFrame({
        "match_id": df["match_id"], "Date": df["Date"], "Surface": df["Surface"],
        "player": df["Player_2"], "opp": df["Player_1"], "won": 1 - df[C.TARGET], "side": 2,
    })
    long = pd.concat([p1, p2], ignore_index=True).sort_values(["match_id", "side"], kind="stable")

    g = long.groupby("player", sort=False)["won"]
    long["n_prior"] = g.cumcount()
    long["wins_prior"] = g.cumsum() - long["won"]
    long["form"] = (
        g.transform(lambda s: s.shift(1).rolling(C.FORM_WINDOW, min_periods=1).mean())
        .fillna(0.5)
    )
    gs = long.groupby(["player", "Surface"], sort=False)["won"]
    long["surf_n_prior"] = gs.cumcount()
    long["surf_wins_prior"] = gs.cumsum() - long["won"]
    gh = long.groupby(["player", "opp"], sort=False)["won"]
    long["h2h_wins_prior"] = gh.cumsum() - long["won"]
    return long


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach pre-match history features for both players to each match row."""
    long = build_long_history(df)
    long["surf_wr"] = _smoothed_rate(long["surf_wins_prior"], long["surf_n_prior"])
    long["exp"] = np.log1p(long["n_prior"])
    cols = ["match_id", "form", "surf_wr", "exp", "h2h_wins_prior"]
    s1 = long[long["side"] == 1][cols].rename(columns=lambda c: c if c == "match_id" else f"{c}_1")
    s2 = long[long["side"] == 2][cols].rename(columns=lambda c: c if c == "match_id" else f"{c}_2")
    out = df.merge(s1, on="match_id").merge(s2, on="match_id")
    out["h2h_diff"] = out["h2h_wins_prior_1"] - out["h2h_wins_prior_2"]
    return out.drop(columns=["h2h_wins_prior_1", "h2h_wins_prior_2"])


# ------------------------------------------------------------ match level ---

FEATURE_COLUMNS = [
    "rank_1", "rank_2", "rank_diff", "log_rank_ratio",
    "pts_1", "pts_2", "pts_diff", "log_pts_ratio",
    "form_1", "form_2", "form_diff",
    "surf_wr_1", "surf_wr_2", "surf_wr_diff",
    "exp_1", "exp_2", "h2h_diff",
    *[f"surface_{s.lower()}" for s in C.SURFACES],
    "round_ord", "series_ord", "best_of", "indoor",
]

# Pairs that swap when we look at the match from the other player's side
_SWAP_PAIRS = [("Rank_1", "Rank_2"), ("Pts_1", "Pts_2"), ("form_1", "form_2"),
               ("surf_wr_1", "surf_wr_2"), ("exp_1", "exp_2")]


def mirror(df: pd.DataFrame) -> pd.DataFrame:
    """Return the same matches seen from Player 2's side (target flipped)."""
    m = df.copy()
    for a, b in _SWAP_PAIRS:
        m[a], m[b] = df[b].values, df[a].values
    m["h2h_diff"] = -df["h2h_diff"]
    if C.TARGET in m:
        m[C.TARGET] = 1 - df[C.TARGET]
    return m


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Turn cleaned rows into the numeric matrix the model trains on."""
    X = pd.DataFrame(index=df.index)
    r1, r2 = df["Rank_1"].astype(float), df["Rank_2"].astype(float)
    p1, p2 = df["Pts_1"].astype(float), df["Pts_2"].astype(float)
    X["rank_1"], X["rank_2"] = r1, r2
    X["rank_diff"] = r1 - r2                         # negative = P1 ranked higher
    X["log_rank_ratio"] = np.log(r1 / r2)
    X["pts_1"], X["pts_2"] = p1, p2
    X["pts_diff"] = p1 - p2
    X["log_pts_ratio"] = np.log1p(p1) - np.log1p(p2)
    X["form_1"], X["form_2"] = df["form_1"], df["form_2"]
    X["form_diff"] = df["form_1"] - df["form_2"]
    X["surf_wr_1"], X["surf_wr_2"] = df["surf_wr_1"], df["surf_wr_2"]
    X["surf_wr_diff"] = df["surf_wr_1"] - df["surf_wr_2"]
    X["exp_1"], X["exp_2"] = df["exp_1"], df["exp_2"]
    X["h2h_diff"] = df["h2h_diff"]
    for s in C.SURFACES:
        X[f"surface_{s.lower()}"] = (df["Surface"] == s).astype(int)
    X["round_ord"] = df["Round"].map(C.ROUND_ORDER).fillna(1).astype(int)
    X["series_ord"] = df["Series"].map(C.SERIES_ORDER).fillna(1).astype(int)
    X["best_of"] = df["Best of"].astype(int)
    X["indoor"] = (df["Court"] == "Indoor").astype(int)
    return X[FEATURE_COLUMNS]


def xy(df: pd.DataFrame, augment: bool = False):
    """Features and target; `augment=True` adds the mirrored view (training only)."""
    if augment:
        df = pd.concat([df, mirror(df)], ignore_index=True)
    return build_feature_matrix(df), df[C.TARGET].astype(int)
