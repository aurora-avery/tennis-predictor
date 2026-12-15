"""Phase 5 - Model interpretation.

Two views of which features matter:
* Built-in (impurity) importance: how much each feature contributed to the
  splits inside the trees.
* Permutation importance: shuffle one feature on unseen test data and measure
  how much accuracy drops. A big drop = the model really relies on it.
Comparing both gives a more reliable picture than either alone.
"""
from __future__ import annotations

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config as C
from .features import FEATURE_COLUMNS, xy


def importance_table(model, test_df: pd.DataFrame, n_repeats: int = 5,
                     sample: int = 8000) -> pd.DataFrame:
    if len(test_df) > sample:
        test_df = test_df.sample(sample, random_state=C.RANDOM_STATE)
    X, y = xy(test_df)
    perm = permutation_importance(model, X, y, n_repeats=n_repeats, scoring="accuracy",
                                  random_state=C.RANDOM_STATE, n_jobs=-1)
    table = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "builtin_importance": model.feature_importances_,
        "permutation_importance": perm.importances_mean,
        "permutation_std": perm.importances_std,
    }).sort_values("permutation_importance", ascending=False)
    return table.reset_index(drop=True)


def run() -> pd.DataFrame:
    model = joblib.load(C.MODEL_PATH)
    table = importance_table(model, pd.read_csv(C.TEST_CSV))
    table.to_csv(C.IMPORTANCE_PATH, index=False)
    return table


if __name__ == "__main__":
    print(run().round(4).to_string(index=False))
