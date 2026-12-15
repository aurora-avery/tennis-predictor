"""Phase 7 - Streamlit predictor app.

    streamlit run app.py
"""
import json

import pandas as pd
import streamlit as st

from src import config as C
from src.predict import MatchConditions, Predictor

st.set_page_config(page_title="Tennis Match Predictor", page_icon="🎾", layout="wide")


@st.cache_resource(show_spinner=False)
def load_predictor():
    # On a fresh deploy (e.g. Streamlit Community Cloud) the model isn't in the
    # repo, so build it once from data/atp_tennis.csv. Takes about a minute.
    if not C.MODEL_PATH.exists() or not C.PLAYER_SNAPSHOT_CSV.exists():
        if not C.RAW_CSV.exists():
            return None
        from src import data_prep, interpret, predict, train
        with st.spinner("First launch: preparing data and training the model (about a minute)…"):
            data_prep.run()
            train.run()
            interpret.run()
            predict.run_holdout()
    return Predictor()


pred = load_predictor()
if pred is None:
    st.error("Dataset not found. Put atp_tennis.csv from Kaggle in data/ and reload.")
    st.stop()
metrics = json.loads(C.METRICS_PATH.read_text()) if C.METRICS_PATH.exists() else {}

st.title("🎾 Tennis Match Predictor")
st.caption("Likelihood to Win, built from ATP match history with a Random Forest. "
           "Player names are only used to look up stats; they are never model features.")

tab_predict, tab_importance, tab_model = st.tabs(["Predict", "Feature importance", "Model"])

with tab_predict:
    last = pd.to_datetime(pred.snapshot["last_match"]).max()
    active_only = st.toggle("Only players active in the last 12 months", value=True)
    since = (last - pd.DateOffset(months=12)).date().isoformat() if active_only else None
    players = pred.players(since)

    c1, c2 = st.columns(2)
    a = c1.selectbox("Player A", players, index=0)
    b = c2.selectbox("Player B", players, index=min(1, len(players) - 1))

    c3, c4, c5, c6 = st.columns(4)
    surface = c3.radio("Surface", ["Hard", "Clay", "Grass"], horizontal=True)
    rnd = c4.selectbox("Round", list(C.ROUND_ORDER)[1:], index=0)
    best_of = c5.radio("Best of", [3, 5], horizontal=True)
    series = c6.selectbox("Series", ["ATP250", "ATP500", "Masters 1000", "Grand Slam"])
    court = "Indoor" if st.checkbox("Indoor court") else "Outdoor"

    if a == b:
        st.warning("Pick two different players.")
    else:
        cond = MatchConditions(surface, rnd, best_of, series, court)
        p = pred.predict(a, b, cond)
        fav, pf = (a, p) if p >= 0.5 else (b, 1 - p)

        st.subheader(f"{fav} is favoured: {pf:.0%}")
        st.progress(p, text=f"{a}  {p:.0%}  ·  {1 - p:.0%}  {b}")

        sa, sb = pred.player_stats(a, surface), pred.player_stats(b, surface)
        wa, wb = pred.head_to_head(a, b)
        st.dataframe(pd.DataFrame({
            a: [sa["rank"], int(sa["pts"]), f"{sa['form']:.0%}", sa["surface_record"],
                f"{sa['wins']}-{sa['matches'] - sa['wins']}", wa],
            b: [sb["rank"], int(sb["pts"]), f"{sb['form']:.0%}", sb["surface_record"],
                f"{sb['wins']}-{sb['matches'] - sb['wins']}", wb],
        }, index=["Rank", "Ranking points", f"Form (last {C.FORM_WINDOW})",
                  f"{surface} record", "Career record", "Head-to-head wins"]).astype(str),
            width="stretch")

        with st.expander("How does this change by surface?"):
            rows = [{"Surface": s, a: pred.predict(a, b, MatchConditions(s, rnd, best_of, series, court))}
                    for s in ["Hard", "Clay", "Grass"]]
            df = pd.DataFrame(rows).set_index("Surface")
            df[b] = 1 - df[a]
            st.bar_chart(df, stack=True)

with tab_importance:
    if C.IMPORTANCE_PATH.exists():
        imp = pd.read_csv(C.IMPORTANCE_PATH)
        st.markdown("**Built-in importance**: how much each feature was used for splits in the trees. "
                    "**Permutation importance**: how much test accuracy drops when that feature is "
                    "shuffled. Agreement between the two is a good sign.")
        l, r = st.columns(2)
        l.bar_chart(imp.set_index("feature")["builtin_importance"].sort_values(ascending=False).head(12),
                    horizontal=True)
        r.bar_chart(imp.set_index("feature")["permutation_importance"].sort_values(ascending=False).head(12),
                    horizontal=True)
        st.dataframe(imp.round(4), width="stretch", hide_index=True)
    else:
        st.info("Run `python -m src.interpret` to compute feature importance.")

with tab_model:
    if metrics:
        st.markdown("Chronological split: **train** up to 2019, **test** 2020–2022, "
                    "**holdout** 2023 onward (never seen until the final exam).")
        st.dataframe(pd.DataFrame(metrics).T, width="stretch")
        st.caption("baseline_higher_rank_accuracy = always pick the higher-ranked player.")
