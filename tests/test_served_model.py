"""
Checks the committed model against the committed table the API serves.

The API answers predictions and rankings from data/processed/field_scores.csv
without running the model, and explanations from models/course_fit_model.pkl.
Both are committed and deployed together, so if one is regenerated without the
other the app would serve numbers the model doesn't produce. These tests run the
real model on the table's stored feature rows and require the stored predictions
to match.

Unlike the rest of the suite they read the real files, not tests/fixtures/.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.app.utils.model_loader import _load_one

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "course_fit_model.pkl"
FIELD_SCORES_PATH = ROOT / "data" / "processed" / "field_scores.csv"

# The table stores predicted_sg as float32 output written to CSV.
ATOL = 1e-5


@pytest.fixture(scope="module")
def served():
    # _load_one applies the API's own checks: manifest hash, library versions
    # and feature list.
    model, meta = _load_one("course_fit", MODEL_PATH)
    assert meta is not None, "committed model has no manifest"
    scores = pd.read_csv(FIELD_SCORES_PATH)
    return model, meta.feature_names, scores


def test_table_has_every_model_feature(served):
    _, features, scores = served
    missing = [f for f in features if f not in scores.columns]
    assert not missing, f"field_scores.csv lacks model features: {missing}"


def test_stored_predictions_match_model(served):
    model, features, scores = served
    predicted = model.predict(scores[features])
    diff = np.abs(predicted - scores["predicted_sg"].to_numpy())
    worst = int(diff.argmax())
    assert diff.max() <= ATOL, (
        f"{int((diff > ATOL).sum())} of {len(scores)} rows differ from the model; "
        f"worst is {scores.iloc[worst][['player_id', 'course_id']].to_dict()} "
        f"by {diff.max():.6f}. Retrain and commit the .pkl and tables together."
    )


def test_course_fit_is_centred_prediction(served):
    _, _, scores = served
    expected = scores["predicted_sg"] - scores.groupby("player_id")["predicted_sg"].transform("mean")
    np.testing.assert_allclose(scores["course_fit"], expected, atol=ATOL)


def test_every_player_scored_at_every_course(served):
    _, _, scores = served
    assert not scores.duplicated(["player_id", "course_id"]).any()
    assert len(scores) == scores["player_id"].nunique() * scores["course_id"].nunique()
