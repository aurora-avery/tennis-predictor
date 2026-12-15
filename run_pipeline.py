"""Run every phase in order: prepare -> train -> interpret -> holdout exam.

    python run_pipeline.py
"""
import json
import sys
import time

from src import config as C
from src import data_prep, interpret, predict, train


def step(title, fn):
    print(f"\n=== {title} ===")
    t = time.time()
    out = fn()
    print(json.dumps(out, indent=2) if isinstance(out, dict) else out)
    print(f"({time.time() - t:.1f}s)")
    return out


if __name__ == "__main__":
    if not C.RAW_CSV.exists():
        sys.exit(f"Dataset not found at {C.RAW_CSV}.\nDownload atp_tennis.csv from Kaggle "
                 "(dissfya/atp-tennis-2000-2023daily-pull) into data/, or run "
                 "`python scripts/make_sample_data.py` for a synthetic sample.")
    step("Phase 2 - Data preparation", data_prep.run)
    step("Phase 4 - Train + test evaluation", train.run)
    step("Phase 5 - Feature importance", lambda: interpret.run().round(4).head(12).to_string(index=False))
    step("Phase 6 - Holdout (final exam)", predict.run_holdout)
    print(f"\nDone. Start the app with:  streamlit run app.py")
