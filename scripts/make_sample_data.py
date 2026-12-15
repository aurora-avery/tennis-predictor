"""Generate a SYNTHETIC dataset with the exact schema of Kaggle's atp_tennis.csv.

Use it only to try the pipeline end-to-end without downloading the real data.
Players are invented ("Synth" surnames); results come from a simple skill model.
For real predictions, download atp_tennis.csv from Kaggle into data/.

    python scripts/make_sample_data.py              # -> data/atp_tennis.csv
    python scripts/make_sample_data.py --years 4 --out data/tiny.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FIRST = ["Alex", "Bruno", "Carlos", "Dmitri", "Elias", "Felix", "Gael", "Hugo", "Ivan",
         "Jonas", "Kai", "Luca", "Marco", "Nico", "Oscar", "Pablo", "Rafa", "Stan",
         "Tomas", "Viktor"]
LAST = ["Synthov", "Synthez", "Synthani", "Synthberg", "Synthson", "Synthini", "Synthova",
        "Synthard", "Synthelli", "Synthman", "Synthic", "Synthero", "Synthlund", "Synthko",
        "Synthbaum"]

CALENDAR = (  # (series, surface, court, best_of, n_per_year)
    [("Grand Slam", "Hard", "Outdoor", 5, 2), ("Grand Slam", "Clay", "Outdoor", 5, 1),
     ("Grand Slam", "Grass", "Outdoor", 5, 1),
     ("Masters 1000", "Hard", "Outdoor", 3, 5), ("Masters 1000", "Clay", "Outdoor", 3, 3),
     ("Masters 1000", "Hard", "Indoor", 3, 1),
     ("ATP500", "Hard", "Outdoor", 3, 6), ("ATP500", "Clay", "Outdoor", 3, 4),
     ("ATP500", "Grass", "Outdoor", 3, 2), ("ATP500", "Hard", "Indoor", 3, 3),
     ("ATP250", "Hard", "Outdoor", 3, 16), ("ATP250", "Clay", "Outdoor", 3, 12),
     ("ATP250", "Grass", "Outdoor", 3, 4), ("ATP250", "Hard", "Indoor", 3, 8)]
)
ROUNDS = {32: "1st Round", 16: "2nd Round", 8: "Quarterfinals", 4: "Semifinals", 2: "The Final"}
SURF_IDX = {"Hard": 0, "Clay": 1, "Grass": 2}


def generate(start_year=2000, end_year=2026, n_players=320, seed=7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = [f"{FIRST[i % len(FIRST)]} {LAST[(i // len(FIRST)) % len(LAST)]}"
             + (f" {i // (len(FIRST) * len(LAST)) + 1}" if i >= len(FIRST) * len(LAST) else "")
             for i in range(n_players)]
    debut = rng.uniform(start_year - 8, end_year - 2, n_players)
    base = rng.normal(0, 1, n_players)
    surf_mod = rng.normal(0, 0.35, (n_players, 3))

    def skill(year):
        age = year - debut                                     # years on tour
        curve = np.where(age < 0, -9, -0.025 * (age - 6) ** 2 + 0.8)
        return base + curve

    rows = []
    for year in range(start_year, end_year + 1):
        events = [e for e in CALENDAR for _ in range(e[4])]
        rng.shuffle(events)
        days = np.sort(rng.choice(np.arange(5, 330), len(events), replace=False))
        if year == end_year:
            events, days = events[:len(events) // 2], days[:len(events) // 2]
        for (series, surface, court, best_of, _), d in zip(events, days):
            date = pd.Timestamp(year, 1, 1) + pd.Timedelta(days=int(d))
            sk = skill(year + d / 365) + rng.normal(0, 0.15, n_players)
            active = np.where(sk > -5)[0]
            order = active[np.argsort(-sk[active])]
            rank = np.full(n_players, 9999)
            rank[order] = np.arange(1, len(order) + 1) + rng.integers(0, 3, len(order))
            pts = np.maximum(10, 12000 * np.exp(-rank / 18) + rng.normal(0, 40, n_players)).astype(int)
            strength = sk + surf_mod[:, SURF_IDX.get(surface, 0)]
            # Top seeds enter bigger events; draw of 32
            pool = order[: 40 if series in ("Grand Slam", "Masters 1000") else 120]
            draw = list(rng.choice(pool, 32, replace=False))
            rng.shuffle(draw)
            tname = f"{series} Synth Open {surface} #{len(rows) % 97}"
            while len(draw) > 1:
                rnd, nxt = ROUNDS[len(draw)], []
                for a, b in zip(draw[::2], draw[1::2]):
                    k = 1.4 if best_of == 5 else 1.1
                    p_a = 1 / (1 + np.exp(-k * (strength[a] - strength[b])))
                    winner = a if rng.random() < p_a else b
                    nxt.append(winner)
                    p1, p2 = (a, b) if rng.random() < 0.5 else (b, a)
                    pp1 = p_a if p1 == a else 1 - p_a
                    sets = "6-4 6-3" if best_of == 3 else "6-4 6-3 7-5"
                    rows.append({
                        "Tournament": tname, "Date": date.date().isoformat(), "Series": series,
                        "Court": court, "Surface": surface, "Round": rnd, "Best of": best_of,
                        "Player_1": names[p1], "Player_2": names[p2], "Winner": names[winner],
                        "Rank_1": int(rank[p1]), "Rank_2": int(rank[p2]),
                        "Pts_1": int(pts[p1]) if date >= pd.Timestamp("2005-07-01") else -1,
                        "Pts_2": int(pts[p2]) if date >= pd.Timestamp("2005-07-01") else -1,
                        "Odd_1": round(1 / max(pp1 * 1.05, 0.01), 2),
                        "Odd_2": round(1 / max((1 - pp1) * 1.05, 0.01), 2),
                        "Score": sets,
                    })
                draw = nxt
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "atp_tennis.csv"))
    ap.add_argument("--start", type=int, default=2000)
    ap.add_argument("--end", type=int, default=2026)
    ap.add_argument("--players", type=int, default=320)
    a = ap.parse_args()
    df = generate(a.start, a.end, a.players)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"Wrote {len(df):,} synthetic matches -> {a.out}")
