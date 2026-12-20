"""
End-to-end tests for the data, prediction, ranking and explanation endpoints,
reading the fixture tables in tests/fixtures/processed/ (a slice of what
`python -m pipeline.train` writes).
Run with: pytest tests/test_endpoints.py -v
"""

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.data import DataService
from backend.app.utils.model_loader import ModelCache, save_model
from pipeline.features import ALL_FEATURES
from tests.conftest import FIXTURES_DIR

client = TestClient(app)

# IDs in the fixture CSVs. Two different players share the name "T. Lee".
VALID_PLAYER = "9478"          # S. Scheffler
NO_HISTORY_PLAYER = "9261"     # A. Ancer, never played Augusta in the fixture
SAME_NAME_PLAYERS = ("4848", "9131")
VALID_COURSE = "Augusta National"
OTHER_COURSE = "TPC Sawgrass"

SCORES = pd.read_csv(FIXTURES_DIR / "processed" / "field_scores.csv", dtype={"player_id": str})


def fixture_row(player_id: str, course_id: str) -> pd.Series:
    return SCORES[(SCORES.player_id == player_id) & (SCORES.course_id == course_id)].iloc[0]


@pytest.fixture(autouse=True)
def fresh_caches():
    DataService.clear_cache()
    ModelCache.clear()
    yield
    DataService.clear_cache()
    ModelCache.clear()


@pytest.fixture
def course_fit_model(tmp_path):
    """A small course fit model on ALL_FEATURES, loaded as the API loads it."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, len(ALL_FEATURES))), columns=ALL_FEATURES)
    model = xgb.XGBRegressor(n_estimators=10, max_depth=2).fit(X, X["sg_total_last_10"] + rng.normal(size=200))
    save_model(model, tmp_path / "course_fit.pkl", ALL_FEATURES, "test")
    ModelCache.load_models({"course_fit": tmp_path / "course_fit.pkl"})
    return model


def predict(player_id: str, course_id: str):
    return client.post("/api/predictions/player-outcome", json={"player_id": player_id, "course_id": course_id})


# ---------------------------------------------------------------------------
# /api/data/courses
# ---------------------------------------------------------------------------

def test_get_courses_shape():
    response = client.get("/api/data/courses")
    assert response.status_code == 200
    data = response.json()
    assert data["total_courses"] == len(data["courses"]) == 2
    augusta = next(c for c in data["courses"] if c["id"] == VALID_COURSE)
    assert augusta["name"] == "Augusta National Golf Club"
    assert augusta["par"] == 72


# ---------------------------------------------------------------------------
# /api/data/players
# ---------------------------------------------------------------------------

def test_get_players_returns_ids_and_names():
    response = client.get("/api/data/players")
    assert response.status_code == 200
    data = response.json()
    assert data["total_players"] == len(data["players"]) == 4
    assert {"id": VALID_PLAYER, "name": "S. Scheffler"} in data["players"]


def test_players_with_the_same_name_keep_separate_ids():
    players = client.get("/api/data/players").json()["players"]
    lees = [p["id"] for p in players if p["name"] == "T. Lee"]
    assert sorted(lees) == sorted(SAME_NAME_PLAYERS)


def test_get_players_sorted_by_surname():
    players = client.get("/api/data/players").json()["players"]
    surnames = [p["name"].split(" ", 1)[-1].lower() for p in players]
    assert surnames == sorted(surnames)


def test_player_stats_come_from_the_players_table():
    data = client.get(f"/api/data/stats/player/{VALID_PLAYER}").json()
    assert data["name"] == "S. Scheffler"
    assert data["statistics"]["sg_total_last_10"] == pytest.approx(2.019)
    assert client.get("/api/data/stats/player/nobody").status_code == 404


# ---------------------------------------------------------------------------
# /api/predictions/player-outcome
# ---------------------------------------------------------------------------

def test_predict_missing_course_field_returns_422():
    response = client.post("/api/predictions/player-outcome", json={"player_id": VALID_PLAYER})
    assert response.status_code == 422


def test_predict_missing_player_field_returns_422():
    response = client.post("/api/predictions/player-outcome", json={"course_id": VALID_COURSE})
    assert response.status_code == 422


def test_predict_unknown_player_returns_404():
    response = predict("ghost_player_xyz", VALID_COURSE)
    assert response.status_code == 404
    # main.py's custom exception handler returns {"error": ..., "timestamp": ...}
    assert "not found" in response.json()["error"].lower()


def test_predict_by_name_is_not_an_id():
    assert predict("S. Scheffler", VALID_COURSE).status_code == 404


def test_predict_unknown_course_returns_404():
    response = predict(VALID_PLAYER, "fake_course_xyz")
    assert response.status_code == 404
    assert "not found" in response.json()["error"].lower()


def test_predict_returns_the_precomputed_scores():
    response = predict(VALID_PLAYER, VALID_COURSE)
    assert response.status_code == 200
    data = response.json()
    row = fixture_row(VALID_PLAYER, VALID_COURSE)

    assert data["player_id"] == VALID_PLAYER
    assert data["player_name"] == "S. Scheffler"
    assert data["course_id"] == VALID_COURSE
    assert data["predicted_sg"] == pytest.approx(row.predicted_sg)
    assert data["course_fit"] == pytest.approx(row.course_fit)
    assert data["outcome_probabilities"] == pytest.approx(
        {"make_cut": row.make_cut_prob, "top_10": row.top_10_prob, "win": row.win_prob}
    )
    assert data["course_history"] == {"sg_avg": pytest.approx(row.course_avg_sg), "appearances": 1}


def test_predict_reports_whether_the_player_is_in_the_simulated_field():
    assert predict(VALID_PLAYER, VALID_COURSE).json()["in_field"] is True
    # The fixture marks A. Ancer as outside the TPC Sawgrass field.
    assert predict("9261", "TPC Sawgrass").json()["in_field"] is False


def test_predict_is_deterministic():
    first, second = predict(VALID_PLAYER, VALID_COURSE).json(), predict(VALID_PLAYER, VALID_COURSE).json()
    first.pop("timestamp"), second.pop("timestamp")
    assert first == second


def test_same_name_players_get_their_own_predictions():
    a, b = (predict(pid, VALID_COURSE).json() for pid in SAME_NAME_PLAYERS)
    assert a["player_name"] == b["player_name"] == "T. Lee"
    assert a["predicted_sg"] != b["predicted_sg"]


def test_predict_without_course_history():
    data = predict(NO_HISTORY_PLAYER, VALID_COURSE).json()
    assert data["course_history"] is None


def test_predict_top_features_need_the_model(course_fit_model):
    features = predict(VALID_PLAYER, VALID_COURSE).json()["top_features"]
    assert 0 < len(features) <= 5
    assert {f["feature"] for f in features} <= set(ALL_FEATURES)


# ---------------------------------------------------------------------------
# /api/rankings
# ---------------------------------------------------------------------------

def rank(courses, top_n=50, **extra):
    body = {"tournament_name": "t", "courses": courses, "top_n": top_n, **extra}
    return client.post("/api/rankings/tournament", json=body)


def test_course_ranking_sorted_by_predicted_sg_by_default():
    data = rank([VALID_COURSE]).json()
    assert data["sort_by"] == "predicted_sg"
    scores = [r["predicted_sg"] for r in data["rankings"]]
    assert len(scores) == 4
    assert scores == sorted(scores, reverse=True)
    assert [r["ranking_score"] for r in data["rankings"]] == scores
    assert [r["rank"] for r in data["rankings"]] == [1, 2, 3, 4]
    assert all(r["player_name"] for r in data["rankings"])


def test_course_ranking_by_course_fit_reorders_the_field():
    by_sg = [r["player_id"] for r in rank([VALID_COURSE]).json()["rankings"]]
    data = rank([VALID_COURSE], sort_by="course_fit").json()
    fits = [r["course_fit"] for r in data["rankings"]]
    assert fits == sorted(fits, reverse=True)
    assert [r["ranking_score"] for r in data["rankings"]] == fits
    expected = list(SCORES[SCORES["course_id"] == VALID_COURSE].sort_values("course_fit_rank")["player_id"])
    assert [r["player_id"] for r in data["rankings"]] == expected
    # The fixture's best predicted player isn't its best fit, so the order changes.
    assert expected != by_sg


def test_ranking_rejects_an_unknown_sort():
    assert rank([VALID_COURSE], sort_by="fit_score").status_code == 422


def test_aggregate_ranking_averages_across_courses():
    data = rank([VALID_COURSE, OTHER_COURSE], top_n=2).json()
    mean_sg = SCORES.groupby("player_id")["predicted_sg"].mean().sort_values(ascending=False)
    assert [r["player_id"] for r in data["aggregate_ranking"]] == list(mean_sg.index[:2])
    assert data["aggregate_ranking"][0]["predicted_sg"] == pytest.approx(mean_sg.iloc[0])


def test_ranking_unknown_course_returns_404():
    assert rank(["fake_course_xyz"]).status_code == 404


def test_player_course_fits():
    data = client.get(f"/api/rankings/player/{VALID_PLAYER}/course-fits").json()
    assert data["courses_analyzed"] == 2
    fits = [c["course_fit"] for c in data["course_fits"]]
    assert fits == sorted(fits, reverse=True)
    assert sum(fits) == pytest.approx(0)
    by_course = {c["course_id"]: c for c in data["course_fits"]}
    row = fixture_row(VALID_PLAYER, OTHER_COURSE)
    assert by_course[OTHER_COURSE]["predicted_sg"] == pytest.approx(row.predicted_sg)
    assert by_course[OTHER_COURSE]["course_fit"] == pytest.approx(row.course_fit)
    assert by_course[OTHER_COURSE]["predicted_rank"] == row.predicted_rank
    assert by_course[OTHER_COURSE]["course_fit_rank"] == row.course_fit_rank
    assert client.get("/api/rankings/player/nobody/course-fits").status_code == 404


def test_course_difficulty_summarises_the_field_scores():
    data = client.get(f"/api/rankings/course/{VALID_COURSE}/difficulty").json()
    field = SCORES[SCORES.course_id == VALID_COURSE]
    assert data["course_id"] == VALID_COURSE
    assert data["players_analyzed"] == field.player_id.nunique()
    assert data["mean_course_fit"] == pytest.approx(field.course_fit.mean())
    assert data["course_fit_std"] == pytest.approx(field.course_fit.std())
    assert data["mean_predicted_sg"] == pytest.approx(field.predicted_sg.mean())
    assert data["predicted_sg_std"] == pytest.approx(field.predicted_sg.std())
    assert data["courses_ranked"] == SCORES.course_id.nunique()


def test_course_selectivity_rank_orders_courses_by_fit_spread():
    by_course = {c: client.get(f"/api/rankings/course/{c}/difficulty").json() for c in (VALID_COURSE, OTHER_COURSE)}
    most_selective = max(by_course.values(), key=lambda d: d["course_fit_std"])
    assert most_selective["selectivity_rank"] == 1
    assert sorted(d["selectivity_rank"] for d in by_course.values()) == [1, 2]


def test_course_difficulty_unknown_course_returns_404():
    assert client.get("/api/rankings/course/fake_course_xyz/difficulty").status_code == 404


# ---------------------------------------------------------------------------
# /api/data/info and removed endpoints
# ---------------------------------------------------------------------------

def test_data_info_reports_only_what_the_tables_hold():
    data = client.get("/api/data/info").json()
    assert data["players"] == len(pd.read_csv(FIXTURES_DIR / "processed" / "players.csv"))
    assert data["courses"] == len(pd.read_csv(FIXTURES_DIR / "processed" / "courses.csv"))
    assert data["last_updated"] == DataService.last_modified("field_scores.csv")
    assert set(data) == {"players", "courses", "last_updated"}


def test_placeholder_endpoints_are_gone():
    assert client.post("/api/data/update-stats").status_code == 404
    assert client.get(f"/api/predictions/historical/{VALID_PLAYER}").status_code == 404


def test_predict_reports_no_confidence():
    assert "confidence" not in predict(VALID_PLAYER, VALID_COURSE).json()


# ---------------------------------------------------------------------------
# /api/explanations
# ---------------------------------------------------------------------------

def explain(player_id=VALID_PLAYER, course_id=VALID_COURSE, top_n=50):
    return client.post("/api/explanations/local", json={"player_id": player_id, "course_id": course_id, "top_n": top_n})


def test_explanation_contributions_sum_to_the_prediction(course_fit_model):
    response = explain()
    assert response.status_code == 200
    local = response.json()["local_explanation"]

    row = fixture_row(VALID_PLAYER, VALID_COURSE)
    X = pd.DataFrame([row[ALL_FEATURES].astype(float)], columns=ALL_FEATURES)
    expected = float(course_fit_model.predict(X)[0])
    total = local["base_value"] + sum(f["shap_value"] for f in local["top_features"])
    assert total == pytest.approx(expected, abs=1e-4)
    assert local["prediction"] == pytest.approx(expected, abs=1e-4)
    # Largest contributions first.
    sizes = [f["importance"] for f in local["top_features"]]
    assert sizes == sorted(sizes, reverse=True)


def test_explanation_unknown_player_returns_404(course_fit_model):
    assert explain(player_id="nobody").status_code == 404


def test_explanation_without_model_returns_503():
    assert explain().status_code == 503


def test_global_feature_importance_uses_feature_names(course_fit_model):
    features = client.get("/api/explanations/feature-importance?top_n=5").json()
    assert len(features) == 5
    assert {f["feature"] for f in features} <= set(ALL_FEATURES)
