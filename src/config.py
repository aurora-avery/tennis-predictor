"""Central configuration for the Tennis Match Predictor.

Everything that a phase needs to agree on (paths, split dates, column names,
model settings) lives here so the other modules never hard-code it.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

RAW_CSV = DATA_DIR / "atp_tennis.csv"          # Kaggle: dissfya/atp-tennis-2000-2023daily-pull
TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"
HOLDOUT_CSV = PROCESSED_DIR / "holdout.csv"
PLAYER_SNAPSHOT_CSV = PROCESSED_DIR / "player_snapshot.csv"
MODEL_PATH = MODELS_DIR / "random_forest.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"
IMPORTANCE_PATH = REPORTS_DIR / "feature_importance.csv"

# Columns in the raw Kaggle file
RAW_COLUMNS = [
    "Tournament", "Date", "Series", "Court", "Surface", "Round", "Best of",
    "Player_1", "Player_2", "Winner", "Rank_1", "Rank_2", "Pts_1", "Pts_2",
    "Odd_1", "Odd_2", "Score",
]

# Columns that reveal the result or already contain a prediction -> never features
LEAKAGE_COLUMNS = ["Winner", "Score", "Odd_1", "Odd_2"]
# Identity columns -> the model learns from rank/points, not names
IDENTITY_COLUMNS = ["Player_1", "Player_2", "Tournament"]

TARGET = "player1_wins"

# Ranking points are stored as -1 (missing) before this date
POINTS_AVAILABLE_FROM = "2005-07-01"

# Chronological split (never random: a random split lets the model see the future)
TRAIN_END = "2020-01-01"     # train:   2005-07 .. 2019
TEST_END = "2023-01-01"      # test:    2020 .. 2022
#                              holdout: 2023 .. today (the "final exam")

SURFACES = ["Hard", "Clay", "Grass", "Carpet"]
ROUND_ORDER = {
    "Round Robin": 0, "1st Round": 1, "2nd Round": 2, "3rd Round": 3,
    "4th Round": 4, "Quarterfinals": 5, "Semifinals": 6, "The Final": 7,
}
SERIES_ORDER = {
    "ATP250": 1, "International": 1,
    "ATP500": 2, "International Gold": 2,
    "Masters 1000": 3, "Masters": 3,
    "Masters Cup": 4,
    "Grand Slam": 5,
}

# Rolling-history settings
FORM_WINDOW = 10          # recent form = win rate over last N matches
PRIOR_MATCHES = 5         # Bayesian smoothing toward 50% for players with few matches

RANDOM_STATE = 42
RF_PARAMS = dict(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=20,
    max_features="sqrt",
    n_jobs=-1,
    random_state=RANDOM_STATE,
)
