"""Phase 4 - Model building.

Trains a Random Forest on train.csv (mirrored so player order doesn't matter),
evaluates on test.csv, and compares against a simple "higher-ranked player
wins" baseline. Saves the model to models/random_forest.joblib.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from . import config as C
from .features import FEATURE_COLUMNS, build_feature_matrix, mirror, xy


def symmetric_proba(model, df: pd.DataFrame) -> np.ndarray:
    """P(player 1 wins), averaged over both orderings so P(A>B) = 1 - P(B>A)."""
    p_fwd = model.predict_proba(build_feature_matrix(df))[:, 1]
    p_rev = model.predict_proba(build_feature_matrix(mirror(df)))[:, 1]
    return (p_fwd + (1 - p_rev)) / 2


def evaluate(model, df: pd.DataFrame) -> dict:
    y = df[C.TARGET].astype(int).values
    p = symmetric_proba(model, df)
    baseline = (df["Rank_1"] < df["Rank_2"]).astype(int).values
    return {
        "n": int(len(df)),
        "accuracy": round(accuracy_score(y, p >= 0.5), 4),
        "baseline_higher_rank_accuracy": round(accuracy_score(y, baseline), 4),
        "roc_auc": round(roc_auc_score(y, p), 4),
        "log_loss": round(log_loss(y, p), 4),
        "brier": round(brier_score_loss(y, p), 4),
    }


def train(train_df: pd.DataFrame) -> RandomForestClassifier:
    X, y = xy(train_df, augment=True)
    model = RandomForestClassifier(**C.RF_PARAMS)
    model.fit(X, y)
    model.feature_names_ = FEATURE_COLUMNS
    return model


def run() -> dict:
    C.MODELS_DIR.mkdir(exist_ok=True)
    C.REPORTS_DIR.mkdir(exist_ok=True)
    train_df = pd.read_csv(C.TRAIN_CSV)
    test_df = pd.read_csv(C.TEST_CSV)
    model = train(train_df)
    joblib.dump(model, C.MODEL_PATH, compress=3)
    metrics = {"train": evaluate(model, train_df), "test": evaluate(model, test_df)}
    existing = json.loads(C.METRICS_PATH.read_text()) if C.METRICS_PATH.exists() else {}
    existing.update(metrics)
    C.METRICS_PATH.write_text(json.dumps(existing, indent=2))
    return metrics


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
