"""Phase 6 - Live prediction.

`Predictor` turns two player names + match conditions into a win probability,
using each player's most recent rank/points and history. Player names are only
used here to look stats up - they are never model features.

Running this module also performs the final exam: scoring the holdout set the
model has never seen.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .train import evaluate, symmetric_proba


@dataclass
class MatchConditions:
    surface: str = "Hard"
    round: str = "1st Round"
    best_of: int = 3
    series: str = "ATP250"
    court: str = "Outdoor"


class Predictor:
    def __init__(self, model=None, snapshot: pd.DataFrame | None = None,
                 h2h: pd.DataFrame | None = None):
        self.model = model if model is not None else joblib.load(C.MODEL_PATH)
        snap = snapshot if snapshot is not None else pd.read_csv(C.PLAYER_SNAPSHOT_CSV)
        self.snapshot = snap.set_index("player")
        h = h2h if h2h is not None else pd.read_csv(C.PROCESSED_DIR / "h2h.csv")
        self.h2h = h.set_index(["player", "opp"])["wins"]

    # -- lookups ---------------------------------------------------------
    def players(self, active_since: str | None = None) -> list[str]:
        s = self.snapshot
        s = s[s["rank"] > 0]
        if active_since:
            s = s[pd.to_datetime(s["last_match"]) >= active_since]
        return s.sort_values("rank").index.tolist()

    def player_stats(self, name: str, surface: str) -> dict:
        if name not in self.snapshot.index:
            raise KeyError(f"Unknown player: {name}")
        r = self.snapshot.loc[name]
        sw, sn = r[f"{surface.lower()}_wins"], r[f"{surface.lower()}_matches"]
        return {
            "rank": int(r["rank"]), "pts": max(float(r["pts"]), 0.0),
            "form": float(r["form"]),
            "surf_wr": (sw + 0.5 * C.PRIOR_MATCHES) / (sn + C.PRIOR_MATCHES),
            "exp": float(np.log1p(r["matches"])),
            "matches": int(r["matches"]), "wins": int(r["wins"]),
            "surface_record": f"{int(sw)}-{int(sn - sw)}",
        }

    def head_to_head(self, a: str, b: str) -> tuple[int, int]:
        return int(self.h2h.get((a, b), 0)), int(self.h2h.get((b, a), 0))

    # -- prediction ------------------------------------------------------
    def match_row(self, a: str, b: str, cond: MatchConditions) -> pd.DataFrame:
        sa, sb = self.player_stats(a, cond.surface), self.player_stats(b, cond.surface)
        wa, wb = self.head_to_head(a, b)
        return pd.DataFrame([{
            "Rank_1": sa["rank"], "Rank_2": sb["rank"], "Pts_1": sa["pts"], "Pts_2": sb["pts"],
            "form_1": sa["form"], "form_2": sb["form"],
            "surf_wr_1": sa["surf_wr"], "surf_wr_2": sb["surf_wr"],
            "exp_1": sa["exp"], "exp_2": sb["exp"], "h2h_diff": wa - wb,
            "Surface": cond.surface, "Round": cond.round, "Best of": cond.best_of,
            "Series": cond.series, "Court": cond.court,
        }])

    def predict(self, a: str, b: str, cond: MatchConditions | None = None) -> float:
        """Probability that player `a` beats player `b`."""
        if a == b:
            raise ValueError("Pick two different players")
        cond = cond or MatchConditions()
        return float(symmetric_proba(self.model, self.match_row(a, b, cond))[0])


def run_holdout() -> dict:
    """Final exam on matches the model has never seen."""
    model = joblib.load(C.MODEL_PATH)
    result = evaluate(model, pd.read_csv(C.HOLDOUT_CSV))
    metrics = json.loads(C.METRICS_PATH.read_text()) if C.METRICS_PATH.exists() else {}
    metrics["holdout"] = result
    C.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return result


if __name__ == "__main__":
    print(json.dumps(run_holdout(), indent=2))
    p = Predictor()
    top = p.players()[:2]
    if len(top) == 2:
        print(f"{top[0]} vs {top[1]} on hard: {p.predict(*top):.1%}")
