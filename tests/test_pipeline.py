"""Tests for the shared feature code and the training pipeline, on small synthetic data."""

import numpy as np
import pandas as pd
import pytest

import pipeline.train as train_mod
from backend.app.utils.model_loader import ModelCache
from pipeline.features import (
    ALL_FEATURES,
    COURSE_FEATURES,
    SG_COLS,
    build_field,
    build_model_table,
    engineer,
    split_by_season,
)

COURSE_IDS = ["Course A", "Course B"]


@pytest.fixture
def courses():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"course_id": COURSE_IDS, **{c: rng.uniform(1, 100, 2) for c in COURSE_FEATURES}})


@pytest.fixture
def events():
    """8 players x 24 events over three seasons, alternating between two courses."""
    rng = np.random.default_rng(1)
    rows = []
    for player in range(8):
        for i in range(24):
            event = i
            course = COURSE_IDS[i % 2]
            pos = float(rng.integers(1, 70))
            rows.append({
                "player_key": player,
                "player": f"P. Player{player}",
                "event": event,
                "course": f"{course} - Somewhere",
                "course_id": course,
                "date": pd.Timestamp("2020-01-06") + pd.Timedelta(weeks=6 * i),
                "season": 2020 + i // 8,
                "made_cut": int(pos <= 50),
                "pos": pos if pos <= 50 else np.nan,
                "no_cut": 0,
                **{c: rng.normal() for c in SG_COLS},
            })
    df = pd.DataFrame(rows)
    # Guarantee at least one winner per event so every classifier sees both classes.
    df.loc[df.groupby("event").head(1).index, ["pos", "made_cut"]] = [1.0, 1]
    return df.sort_values(["player_key", "date"]).reset_index(drop=True)


@pytest.fixture
def small_xgb(monkeypatch):
    monkeypatch.setattr(train_mod, "XGB_PARAMS", {**train_mod.XGB_PARAMS, "n_estimators": 5})


@pytest.fixture(autouse=True)
def clean_cache():
    ModelCache.clear()
    yield
    ModelCache.clear()


def test_form_features_use_only_earlier_events(events):
    out = engineer(events)
    one = out[out["player_key"] == 0].reset_index(drop=True)

    # First events have too little history.
    assert one.loc[:4, "sg_total_last_10"].isna().all()
    # Row 12 averages rows 2-11, never itself.
    assert one.loc[12, "sg_total_last_10"] == pytest.approx(one.loc[2:11, "sg_total"].mean())
    # Course history only counts earlier visits to the same course.
    same_course = one[one["course"] == one.loc[12, "course"]]
    earlier = same_course[same_course.index < 12]
    assert one.loc[12, "course_appearances"] == len(earlier)
    assert one.loc[12, "course_avg_sg"] == pytest.approx(earlier["sg_total"].mean())


def test_course_history_follows_course_id_across_renames(events, courses):
    # Course A's Kaggle name changes partway through; history must not reset.
    renamed = events.copy()
    later = (renamed["course_id"] == "Course A") & (renamed["season"] >= 2021)
    renamed.loc[later, "course"] = "Course A (renamed) - Somewhere"

    trained = engineer(renamed)
    one = trained[trained["player_key"] == 0]
    at_a = one[one["course_id"] == "Course A"]
    assert at_a["course_appearances"].tolist() == list(range(len(at_a)))

    # The serving row agrees with what training would compute for the next visit.
    field = build_field(trained, courses, ["Course A"], season=2022, min_events=5)
    row = field[field["player_key"] == 0].iloc[0]
    assert row["course_appearances"] == len(at_a)
    assert row["course_avg_sg"] == pytest.approx(at_a["sg_total"].mean())


def test_model_table_has_every_feature_and_target(events, courses):
    table = build_model_table(engineer(events), courses)

    assert set(ALL_FEATURES) <= set(table.columns)
    assert (table["prior_events"] >= 5).all()
    assert table["win"].sum() == (table["pos"] == 1).sum()
    assert ((table["top_10"] == 1) <= (table["made_cut"] == 1)).all()


def test_trained_models_load_with_the_notebook_feature_list(events, courses, tmp_path, small_xgb):
    table = build_model_table(engineer(events), courses)
    train_mod.save_all(train_mod.fit_final(table), tmp_path, "test-v1")

    names = list(train_mod.MODEL_SPECS)
    loaded = ModelCache.load_models({n: tmp_path / f"{n}.pkl" for n in names})

    assert loaded == {n: True for n in names}
    for name in names:
        assert ModelCache.get_feature_names(name) == ALL_FEATURES
        assert ModelCache.get_metadata(name).model_version == "test-v1"


def test_field_rows_score_with_the_trained_model(events, courses, small_xgb):
    engineered = engineer(events)
    model = train_mod.fit_final(build_model_table(engineered, courses))["course_fit_model"]

    field = build_field(engineered, courses, COURSE_IDS, season=2022, min_events=5)

    assert len(field) == 8 * len(COURSE_IDS)
    assert field[ALL_FEATURES].notna().all().all()
    # Form going into the next event includes the player's latest result.
    last = engineered[engineered["player_key"] == 0].tail(10)["sg_total"].mean()
    assert field.loc[field["player_key"] == 0, "sg_total_last_10"].iloc[0] == pytest.approx(last)
    assert np.isfinite(model.predict(field[ALL_FEATURES])).all()


def test_made_cut_is_scored_only_on_events_with_a_cut(events, courses):
    table = build_model_table(engineer(events), courses)
    table.loc[table["season"] == 2021, "no_cut"] = 1

    for rows_for in (train_mod.CLASSIFIER_SPECS["classifier_made_cut"][2], train_mod.SIM_OUTCOMES["sim_made_cut"][1]):
        assert not (rows_for(table)["season"] == 2021).any()


SIM_PARAMS = {"tau": 0.8, "sigma": 3.0, "replacement_mu": -0.6}


def test_simulated_history_fields_include_entrants_without_model_rows(events, courses):
    engineered = engineer(events)
    table = build_model_table(engineered, courses)
    event = table["event"].max()
    rows = table[table["event"] == event].iloc[:5]

    (field,) = train_mod.event_fields(engineered, rows, np.zeros(len(rows)), mu_rep=-1.0)

    entrants = engineered[engineered["event"] == event]
    assert len(field["mu"]) == len(entrants)
    assert list(field["mu"][:5]) == [0.0] * 5
    assert (field["mu"][5:] == -1.0).all()
    assert field["cut"] == entrants["made_cut"].sum()


def test_evaluate_scores_the_simulation_and_the_classifiers(events, courses, small_xgb):
    engineered = engineer(events)
    table = build_model_table(engineered, courses)
    train, test = split_by_season(table)

    metrics = train_mod.evaluate(train, test, engineered, n_sims=500,
                                 sim_params=SIM_PARAMS)

    assert {"course_fit_model", *train_mod.SIM_OUTCOMES, *train_mod.CLASSIFIER_SPECS} == set(metrics.index)
    assert (metrics["test rows"] == len(test)).all()


def test_fit_sim_params_picks_from_the_grid(events, courses, small_xgb):
    engineered = engineer(events)
    table = build_model_table(engineered, courses)
    grid = {"tau": [0.5, 1.0], "sigma": [2.0, 3.0]}

    params = train_mod.fit_sim_params(table, engineered, grid=grid, n_sims=200)

    assert params["tau"] in grid["tau"] and params["sigma"] in grid["sigma"]
    assert np.isfinite(params["replacement_mu"])


def test_serving_tables_score_every_player_at_every_course(events, courses, tmp_path, small_xgb):
    engineered = engineer(events)
    table = build_model_table(engineered, courses)
    models = train_mod.fit_final(table)
    names = pd.DataFrame({"course_id": COURSE_IDS, "course_name": ["Course A Club", "Course B Club"]})
    metrics = train_mod.evaluate(*split_by_season(table), engineered, sim_params=SIM_PARAMS, n_sims=500)

    paths = train_mod.write_serving_tables(
        models, engineered, courses, tmp_path, SIM_PARAMS, course_names=names, metrics=metrics, n_sims=2_000
    )

    scores = pd.read_csv(paths["field_scores"], dtype={"player_id": str})
    players = pd.read_csv(paths["players"], dtype={"player_id": str})
    course_table = pd.read_csv(paths["courses"])

    # Defaults to the latest season (2022 in the fixture) for the active field.
    assert len(players) == 8
    assert set(players["player_id"]) == {str(k) for k in range(8)}
    assert len(scores) == len(players) * len(COURSE_IDS)
    assert set(scores["player_id"]) == set(players["player_id"])
    assert list(course_table["course_name"]) == ["Course A Club", "Course B Club"]

    assert np.isfinite(scores["predicted_sg"]).all()
    for col in ["make_cut_prob", "top_10_prob", "win_prob"]:
        assert scores[col].between(0, 1).all()
    # Each course's field is its latest event's size (8 here), and its probabilities add up.
    for _, course in scores.groupby("course_id"):
        field = course[course["in_field"]]
        assert len(field) == 8
        assert field["win_prob"].sum() == pytest.approx(1)
        assert (field["win_prob"] <= field["top_10_prob"]).all()
        assert (field["top_10_prob"] <= field["make_cut_prob"]).all()
    assert set(ALL_FEATURES) <= set(scores.columns)
    # Course fit is the prediction minus the player's own mean, so it sums to 0 per player.
    player_mean = scores.groupby("player_id")["predicted_sg"].transform("mean")
    assert scores["course_fit"].to_numpy() == pytest.approx((scores["predicted_sg"] - player_mean).to_numpy())
    assert scores.groupby("player_id")["course_fit"].sum().to_numpy() == pytest.approx(0, abs=1e-6)
    # The ranks order each course's field by their own score.
    for _, course in scores.groupby("course_id"):
        assert list(course.sort_values("predicted_rank")["predicted_sg"]) == sorted(course["predicted_sg"], reverse=True)
        assert list(course.sort_values("course_fit_rank")["course_fit"]) == sorted(course["course_fit"], reverse=True)

    # The stored features reproduce the stored score.
    refit = models["course_fit_model"].predict(scores[ALL_FEATURES])
    assert refit == pytest.approx(scores["predicted_sg"].to_numpy(), abs=1e-5)

    assert paths["metrics"].exists()
    assert not list(tmp_path.glob("*.tmp"))
