# 🎾 Tennis Match Predictor

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://tennis-predictor-app.streamlit.app)

**▶ Try the live app: [tennis-predictor-app.streamlit.app](https://tennis-predictor-app.streamlit.app)**. Pick any two ATP players, a surface and a round, and see each player's chance of winning.

A rebuild of the project from the IBM SkillsBuild webinar *From Tennis Data to AI Predictions: A Hands-on Lab with IBM Bob*.
It's a simple **Likelihood to Win** model, based on the feature IBM runs at Wimbledon and the US Open. A Random Forest trained on ATP match history predicts who wins, and a Streamlit app wraps it.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Get the data. Download atp_tennis.csv from Kaggle into data/:
#    https://www.kaggle.com/datasets/dissfya/atp-tennis-2000-2023daily-pull
#    (No Kaggle yet? This makes a synthetic file with the same columns:)
#    python scripts/make_sample_data.py

python run_pipeline.py             # prepare -> train -> interpret -> holdout exam
pytest -q                          # 14 tests
streamlit run app.py               # opens http://localhost:8501
```

## Project layout

| Phase | File | What it does |
|---|---|---|
| 1 Setup | `requirements.txt`, `src/config.py` | Libraries, paths, split dates, model settings |
| 2 Data prep | `src/data_prep.py` | Target `player1_wins`, drop leakage (Winner, Score, odds) and names, drop `-1` missing points (pre-July 2005), **chronological** split |
| 3 Features | `src/features.py` | Rank/points gaps, encoded surface/round/series, plus pre-match history: recent form, surface win rate, head-to-head, experience |
| 4 Model | `src/train.py` | Random Forest; compared to a "higher rank wins" baseline |
| 5 Interpretation | `src/interpret.py` | Built-in vs permutation feature importance |
| 6 Live prediction | `src/predict.py` | `Predictor` for any two players + final holdout exam |
| 7 App | `app.py` | Streamlit UI: pick players, surface, round, best-of, series |
| 8 Tests | `tests/test_pipeline.py` | Leakage, chronology, symmetry, predictor, and an app smoke test |

The split is train 2005-07 to 2019 (~70%), test 2020–2022 (~15%), and holdout 2023 onward (~15%).

## Design choices worth knowing

* **No leakage.** History features (form, surface record, H2H) only use matches played *before* the one being predicted. A test checks this.
* **Player order doesn't matter.** Training rows are mirrored, and predictions average both orderings, so P(A beats B) = 1 − P(B beats A).
* **Names never reach the model.** The app uses names only to look up each player's latest rank, points and history.
* **Baseline.** Accuracy is reported next to the "always pick the higher-ranked player" baseline. The webinar's model hit about 64% on its holdout set.

## Ideas to extend (from the webinar)
Try logistic regression or gradient boosting on the same chronological split. Add features such as Elo, fatigue or days since last match, or deploy the app to a cloud service.

## Deploy on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **Create app**, choose this repo, branch `main`, main file `app.py`, and deploy.
3. The trained model (`models/random_forest.joblib`) is committed, so the app starts in seconds and stays within the free tier's memory limit. If the model is ever missing, the app trains one from `data/atp_tennis.csv` on first launch.

To refresh the data, replace `data/atp_tennis.csv` with a newer Kaggle download, run `python run_pipeline.py` locally, and push the updated `models/`, `reports/` and `data/processed/` files. The model is saved with scikit-learn 1.10.0, which `requirements.txt` pins. If you change that version, retrain before pushing.
