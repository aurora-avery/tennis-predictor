# Implementation Plan: Tennis Match Predictor

This is the single source of truth for the project. It follows the webinar's **persistent artifact** pattern: when you start a new IBM Bob task, point it at this file (`@docs/IMPLEMENTATION_PLAN.md`) rather than relying on chat memory, and log each phase in `docs/logs/`.

**Goal:** a web app that predicts the win probability for a match between two ATP players.
**Constraints:** no betting odds and no player names as features. Inspect only the headers and the first 10 rows of the raw data.

| # | Phase | Output | Status |
|---|---|---|---|
| 1 | Project setup | venv, `requirements.txt`, `src/config.py`, README | ✅ |
| 2 | Data preparation | `data/processed/{train,test,holdout}.csv`, player snapshot, H2H | ✅ |
| 3 | Feature engineering | `src/features.py` (25 features, mirroring) | ✅ |
| 4 | Model building | `models/random_forest.joblib`, `reports/metrics.json` | ✅ |
| 5 | Model interpretation | `reports/feature_importance.csv` | ✅ |
| 6 | Live prediction challenge | `src/predict.py`, holdout metrics | ✅ |
| 7 | Streamlit web interface | `app.py` | ✅ |
| 8 | Test & validate | `tests/test_pipeline.py` (14 tests) | ✅ |

## Decisions
* **Split:** chronological by date, never random (a random split would leak the future).
* **Missing data:** ranks and points ≤ 0 mean missing; those rows are dropped after history is computed, so early matches still count toward form.
* **Model:** RandomForest(300 trees, max_depth 12, min_samples_leaf 20). It's robust, needs little tuning, and handles unscaled mixed features.
* **Metric:** accuracy, plus ROC AUC, log loss and Brier score, always shown next to the higher-rank baseline.
