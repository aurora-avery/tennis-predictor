"""Phase 8 - Tests across every component.  Run:  pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_sample_data import generate  # noqa: E402
from src import config as C  # noqa: E402
from src import data_prep  # noqa: E402
from src.features import FEATURE_COLUMNS, add_history_features, build_feature_matrix, mirror, xy  # noqa: E402
from src.predict import MatchConditions, Predictor  # noqa: E402
from src.train import evaluate, symmetric_proba  # noqa: E402


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "atp_tennis.csv"
    generate(2003, 2025, n_players=120, seed=1).to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def prepared(raw):
    df = data_prep.add_target(data_prep.load_raw(raw))
    return add_history_features(df)


@pytest.fixture(scope="module")
def model(prepared):
    clean = data_prep.drop_missing(prepared)
    train, _, _ = data_prep.split_by_time(clean)
    X, y = xy(train, augment=True)
    return RandomForestClassifier(n_estimators=40, max_depth=6, random_state=0).fit(X, y)


# ---------------------------------------------------------------- data prep
def test_target_matches_winner(prepared):
    expected = (prepared["Winner"] == prepared["Player_1"]).astype(int)
    assert (prepared[C.TARGET] == expected).all()


def test_missing_points_dropped(prepared):
    clean = data_prep.drop_missing(prepared)
    assert (clean[["Pts_1", "Pts_2"]] >= 0).all().all()
    assert (clean[["Rank_1", "Rank_2"]] > 0).all().all()
    assert clean["Date"].min() >= pd.Timestamp(C.POINTS_AVAILABLE_FROM)


def test_split_is_chronological_and_disjoint(prepared):
    train, test, hold = data_prep.split_by_time(data_prep.drop_missing(prepared))
    assert train["Date"].max() < test["Date"].min()
    assert test["Date"].max() < hold["Date"].min()
    assert len(set(train.match_id) & set(test.match_id) | set(test.match_id) & set(hold.match_id)) == 0


def test_bad_schema_raises(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"Date": ["2020-01-01"]}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        data_prep.load_raw(p)


# ------------------------------------------------------------ features/leak
def test_no_leakage_or_identity_in_features():
    banned = {c.lower() for c in C.LEAKAGE_COLUMNS + C.IDENTITY_COLUMNS}
    assert not banned & {c.lower() for c in FEATURE_COLUMNS}
    assert not any("odd" in c or "score" in c or "winner" in c for c in FEATURE_COLUMNS)


def test_history_uses_only_past_matches():
    df = pd.DataFrame({
        "Date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
        "Surface": ["Clay"] * 3, "Player_1": ["A", "A", "B"], "Player_2": ["B", "B", "A"],
        C.TARGET: [1, 1, 0], "match_id": [0, 1, 2],
    })
    out = add_history_features(df)
    # First meeting: nobody has history yet
    assert out.loc[0, "form_1"] == 0.5 and out.loc[0, "h2h_diff"] == 0 and out.loc[0, "exp_1"] == 0
    # Second meeting: A won the only earlier match
    assert out.loc[1, "form_1"] == 1.0 and out.loc[1, "form_2"] == 0.0 and out.loc[1, "h2h_diff"] == 1
    # Third meeting, sides swapped: B has lost twice to A
    assert out.loc[2, "h2h_diff"] == -2


def test_mirror_flips_everything(prepared):
    clean = data_prep.drop_missing(prepared).head(200)
    X, Xm = build_feature_matrix(clean), build_feature_matrix(mirror(clean))
    np.testing.assert_allclose(X["rank_diff"], -Xm["rank_diff"])
    np.testing.assert_allclose(X["h2h_diff"], -Xm["h2h_diff"])
    assert (mirror(clean)[C.TARGET] == 1 - clean[C.TARGET]).all()


def test_feature_matrix_is_numeric_and_complete(prepared):
    X = build_feature_matrix(data_prep.drop_missing(prepared))
    assert list(X.columns) == FEATURE_COLUMNS
    assert X.notna().all().all() and np.isfinite(X.values).all()


# ------------------------------------------------------------------- model
def test_model_beats_coin_flip(model, prepared):
    _, test, _ = data_prep.split_by_time(data_prep.drop_missing(prepared))
    m = evaluate(model, test)
    assert m["accuracy"] > 0.6 and m["roc_auc"] > 0.65


def test_probabilities_are_symmetric(model, prepared):
    sample = data_prep.drop_missing(prepared).tail(100)
    p, q = symmetric_proba(model, sample), symmetric_proba(model, mirror(sample))
    np.testing.assert_allclose(p + q, 1.0, atol=1e-9)
    assert ((p >= 0) & (p <= 1)).all()


# --------------------------------------------------------------- predictor
@pytest.fixture(scope="module")
def predictor(model, prepared):
    snap, h2h = data_prep.player_snapshot(prepared)
    return Predictor(model=model, snapshot=snap, h2h=h2h)


def test_predictor_end_to_end(predictor):
    a, b = predictor.players()[:2]
    p = predictor.predict(a, b, MatchConditions("Clay", "The Final", 5, "Grand Slam"))
    assert 0 < p < 1
    assert predictor.predict(b, a, MatchConditions("Clay", "The Final", 5, "Grand Slam")) == pytest.approx(1 - p)


def test_top_player_favoured_over_bottom(predictor):
    ranked = predictor.players()
    assert predictor.predict(ranked[0], ranked[-1]) > 0.5


def test_predictor_rejects_bad_input(predictor):
    a = predictor.players()[0]
    with pytest.raises(ValueError):
        predictor.predict(a, a)
    with pytest.raises(KeyError):
        predictor.predict(a, "Nobody McNoname")


def test_streamlit_app_renders():
    """Smoke test the UI against the real trained artifacts (skipped if absent)."""
    if not C.MODEL_PATH.exists():
        pytest.skip("run `python run_pipeline.py` first")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("favoured" in s.value for s in at.subheader)
