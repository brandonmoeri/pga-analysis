"""
Train the models the API loads, from the same features the notebook evaluates.

    python -m pipeline.train            # writes models/*.pkl, models/*.meta.json, models/outcome_simulation.json
    python -m pipeline.train --out DIR  # somewhere else

The course fit model is scored on the held-out TEST_SEASON first, then refit on
every season (as the notebook's final model is) and written with ``save_model``,
so the .pkl gets a manifest listing exactly the features it was trained on.

Written to --out:
  course_fit_model      XGBRegressor on sg_total (the notebook's "XGBoost: all features")
  outcome_simulation    the tournament simulation's noise (tau, sigma) and the replacement-level
                        SG given to entrants with too little history (JSON)

Made-cut, top-10 and win probabilities come from simulating each event with
``pipeline.simulate`` around the course fit model's predictions, so they add up
across a field. Evaluation also trains per-player XGBoost classifiers for the
same outcomes, as a comparison only; they are not saved.

It also writes the tables the API serves from (``--data-out``, default data/processed/):
  players.csv        one row per player in the field: player_id (the Kaggle player key), name, form
  courses.csv        the curated courses, with names and characteristics
  field_scores.csv   every player at every course: fit score, simulated outcome probabilities, features
  model_metrics.json the held-out scores from evaluation (not written with --skip-eval)
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import brier_score_loss, mean_squared_error, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.utils.model_loader import save_model  # noqa: E402
from pipeline.features import (  # noqa: E402
    ALL_FEATURES, COURSES_CSV, MIN_PRIOR_EVENTS, SG_COLS, TEST_SEASON, build_field, load_model_table,
    split_by_season,
)
from pipeline.simulate import DEFAULT_SIMS, SimParams, _draws, outsider_probs, simulate_event  # noqa: E402

SEED = 42
XGB_PARAMS = dict(
    n_estimators=300, max_depth=3, learning_rate=0.03,
    subsample=0.8, colsample_bytree=0.8, random_state=SEED,
)


def _made_cut_rows(df: pd.DataFrame) -> pd.DataFrame:
    # In no-cut events everyone "makes the cut", which says nothing about the player.
    return df[df["no_cut"] == 0]


# name -> (target, estimator factory, row filter)
Spec = tuple[str, Callable[[], Any], Callable[[pd.DataFrame], pd.DataFrame]]
MODEL_SPECS: Dict[str, Spec] = {
    "course_fit_model": ("sg_total", lambda: xgb.XGBRegressor(**XGB_PARAMS), lambda df: df),
}
# Per-player classifiers for the outcomes, trained in ``evaluate`` only as a comparison
# for the simulation. Not saved: their probabilities don't add up across a field.
CLASSIFIER_SPECS: Dict[str, Spec] = {
    "classifier_made_cut": ("made_cut", lambda: xgb.XGBClassifier(**XGB_PARAMS), _made_cut_rows),
    "classifier_top_10": ("top_10", lambda: xgb.XGBClassifier(**XGB_PARAMS), lambda df: df),
    "classifier_win": ("win", lambda: xgb.XGBClassifier(**XGB_PARAMS), lambda df: df),
}
# Simulated outcome -> (target, row filter), scored on the same rows as the classifiers.
SIM_OUTCOMES: Dict[str, tuple[str, Callable[[pd.DataFrame], pd.DataFrame]]] = {
    "sim_made_cut": ("made_cut", _made_cut_rows),
    "sim_top_10": ("top_10", lambda df: df),
    "sim_win": ("win", lambda df: df),
}

# The grid the simulation's noise is chosen from, and the simulations per event while choosing.
SIM_GRID = {"tau": [0.4, 0.8, 1.2], "sigma": [2.5, 3.0, 3.5]}
GRID_SIMS = 2_000
SIM_PARAMS_FILE = "outcome_simulation.json"

# Served fields: a course with no event in the data gets this field size and cut.
DEFAULT_FIELD_SIZE = 156
DEFAULT_CUT = 65


# ----------------------------------------------------------------------------
# Simulating historical events
# ----------------------------------------------------------------------------

def replacement_mu(events: pd.DataFrame) -> float:
    """
    Mean SG of entrants with too little history for a model row: what they're simulated at.
    Falls back to everyone's mean if no entrant is that new.
    """
    newcomers = events.loc[events["prior_events"] < MIN_PRIOR_EVENTS, "sg_total"]
    return float(newcomers.mean() if len(newcomers) else events["sg_total"].mean())


def event_cut(entrants: pd.DataFrame) -> int | None:
    """The event's cut, as the number who made it, or None for a no-cut event."""
    return None if entrants["no_cut"].max() == 1 else int(entrants["made_cut"].sum())


def event_fields(events: pd.DataFrame, rows: pd.DataFrame, mu: np.ndarray, mu_rep: float) -> List[Dict[str, Any]]:
    """
    One field per event in ``rows``: the model rows first, at their predicted SG ``mu``,
    then the event's other entrants (in ``events`` without a model row) at ``mu_rep``.
    """
    rows = rows.assign(_mu=np.asarray(mu, dtype=float))
    by_event = dict(tuple(events.groupby("event")))
    fields = []
    for event, g in rows.groupby("event", sort=True):
        entrants = by_event[event]
        others = entrants[~entrants["player_key"].isin(g["player_key"])]
        fields.append({
            "index": g.index,
            "mu": np.concatenate([g["_mu"].to_numpy(), np.full(len(others), mu_rep)]),
            "cut": event_cut(entrants),
        })
    return fields


def simulate_rows(
    events: pd.DataFrame, rows: pd.DataFrame, mu: np.ndarray, params: SimParams, mu_rep: float,
    n_sims: int = DEFAULT_SIMS, seed: int = SEED,
) -> pd.DataFrame:
    """Simulated made-cut, top-10 and win probabilities for each of ``rows``, in its own event."""
    out = []
    for i, f in enumerate(event_fields(events, rows, mu, mu_rep)):
        sims = simulate_event(f["mu"], params, f["cut"], n_sims=n_sims, seed=seed + i)
        n = len(f["index"])
        out.append(pd.DataFrame(
            {"made_cut": sims.make_cut[:n], "top_10": sims.top_10[:n], "win": sims.win[:n]}, index=f["index"]
        ))
    return pd.concat(out).loc[rows.index]


def out_of_season_predictions(model_df: pd.DataFrame, features: List[str] = ALL_FEATURES) -> pd.Series:
    """Course fit predictions for each season from a model fit on the other seasons."""
    target, make, _ = MODEL_SPECS["course_fit_model"]
    pred = pd.Series(np.nan, index=model_df.index)
    for season in model_df["season"].unique():
        held_out = model_df["season"] == season
        model = make().fit(model_df.loc[~held_out, features], model_df.loc[~held_out, target])
        pred[held_out] = model.predict(model_df.loc[held_out, features])
    return pred


def fit_sim_params(
    model_df: pd.DataFrame, events: pd.DataFrame, features: List[str] = ALL_FEATURES,
    grid: Dict[str, List[float]] | None = None, n_sims: int = GRID_SIMS,
) -> Dict[str, float]:
    """
    Choose the simulation's noise (tau, sigma) by log loss on made cut, top 10 and win,
    simulating each event in ``model_df`` around out-of-season predictions, so the noise
    matches the model's errors on seasons it hasn't seen. Every grid point uses the same draws.
    """
    grid = grid or SIM_GRID
    mu_rep = replacement_mu(events)
    events = events[events["event"].isin(model_df["event"])]
    fields = event_fields(events, model_df, out_of_season_predictions(model_df, features), mu_rep)
    rng = np.random.default_rng(SEED)
    draws = [_draws(rng, n_sims, len(f["mu"])) for f in fields]

    def log_loss(params: SimParams) -> float:
        total = 0.0
        for f, d in zip(fields, draws):
            sims = simulate_event(f["mu"], params, f["cut"], draws=d)
            rows = model_df.loc[f["index"]]
            n = len(rows)
            outcomes = [("top_10", sims.top_10), ("win", sims.win)]
            if f["cut"] is not None:
                outcomes.append(("made_cut", sims.make_cut))
            for target, p in outcomes:
                p = np.clip(p[:n], 0.5 / n_sims, 1 - 0.5 / n_sims)
                y = rows[target].to_numpy()
                total -= float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
        return total

    scores = {(t, s): log_loss(SimParams(t, s)) for t in grid["tau"] for s in grid["sigma"]}
    tau, sigma = min(scores, key=scores.get)
    return {"tau": float(tau), "sigma": float(sigma), "replacement_mu": mu_rep}


# ----------------------------------------------------------------------------
# Training and evaluation
# ----------------------------------------------------------------------------

def _probability_row(name: str, target: str, y: np.ndarray, pred: np.ndarray, base: float) -> Dict[str, Any]:
    return {
        "model": name, "target": target, "test rows": len(y), "positive rate": y.mean(),
        "metric": "Brier", "score": brier_score_loss(y, pred),
        "baseline": brier_score_loss(y, np.full(len(y), base)),
        "ROC AUC": roc_auc_score(y, pred) if 0 < y.sum() < len(y) else np.nan,
    }


def evaluate(
    train: pd.DataFrame, test: pd.DataFrame, events: pd.DataFrame, features: List[str] = ALL_FEATURES,
    sim_params: Dict[str, float] | None = None, n_sims: int = DEFAULT_SIMS,
) -> pd.DataFrame:
    """
    Fit on ``train`` and score on ``test`` against training-rate baselines: the course fit
    model, the simulated outcomes (noise fitted on ``train`` unless ``sim_params`` is given)
    and, for comparison, per-player classifiers for the same outcomes.
    """
    target, make, _ = MODEL_SPECS["course_fit_model"]
    mu = make().fit(train[features], train[target]).predict(test[features])
    y = test[target].to_numpy()
    base = np.full(len(test), train[target].mean())
    rows = [{
        "model": "course_fit_model", "target": target, "test rows": len(test), "positive rate": np.nan,
        "metric": "RMSE", "score": np.sqrt(mean_squared_error(y, mu)),
        "baseline": np.sqrt(mean_squared_error(y, base)), "ROC AUC": np.nan,
    }]

    if sim_params is None:
        sim_params = fit_sim_params(train, events[events["season"] < test["season"].min()], features)
    params = SimParams(sim_params["tau"], sim_params["sigma"])
    simulated = simulate_rows(events, test, mu, params, sim_params["replacement_mu"], n_sims=n_sims)
    for name, (target, rows_for) in SIM_OUTCOMES.items():
        tr, te = rows_for(train), rows_for(test)
        rows.append(_probability_row(name, target, te[target].to_numpy(),
                                     simulated.loc[te.index, target].to_numpy(), tr[target].mean()))

    for name, (target, make, rows_for) in CLASSIFIER_SPECS.items():
        tr, te = rows_for(train), rows_for(test)
        pred = make().fit(tr[features], tr[target]).predict_proba(te[features])[:, 1]
        rows.append(_probability_row(name, target, te[target].to_numpy(), pred, tr[target].mean()))
    return pd.DataFrame(rows).set_index("model")


def fit_final(model_df: pd.DataFrame, features: List[str] = ALL_FEATURES) -> Dict[str, Any]:
    """Fit every saved model on all seasons."""
    models = {}
    for name, (target, make, rows_for) in MODEL_SPECS.items():
        rows = rows_for(model_df)
        models[name] = make().fit(rows[features], rows[target])
    return models


def save_all(models: Dict[str, Any], out_dir: Path, model_version: str, features: List[str] = ALL_FEATURES) -> List[Path]:
    return [save_model(model, out_dir / f"{name}.pkl", features, model_version) for name, model in models.items()]


def save_sim_params(sim_params: Dict[str, float], out_dir: Path, model_version: str) -> Path:
    payload = {"model_version": model_version, **{k: float(v) for k, v in sim_params.items()}}
    return _write_atomic(Path(out_dir) / SIM_PARAMS_FILE,
                         lambda p: p.write_text(json.dumps(payload, indent=2), encoding="utf-8"))


# ----------------------------------------------------------------------------
# Serving tables
# ----------------------------------------------------------------------------

# Columns of the serving tables, besides the features.
SCORE_COLUMNS = ["predicted_sg", "course_fit", "make_cut_prob", "top_10_prob", "win_prob", "in_field"]
PLAYER_COLUMNS = ["player_id", "player_name", *[f"{c}_last_10" for c in SG_COLS], "prior_events"]


def _write_atomic(path: Path, write: Callable[[Path], None]) -> Path:
    """Write via a temporary file and rename it, so a running API never reads half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    tmp.replace(path)
    return path


def course_formats(events: pd.DataFrame, course_ids) -> Dict[str, tuple[int, int | None]]:
    """Field size and cut for each course, from its most recent event in the data."""
    at_courses = events.dropna(subset=["course_id"])
    latest = at_courses.sort_values("date").groupby("course_id")["event"].last()
    formats = {}
    for course_id in course_ids:
        if course_id in latest.index:
            entrants = at_courses[at_courses["event"] == latest[course_id]]
            formats[course_id] = (len(entrants), event_cut(entrants))
        else:
            formats[course_id] = (DEFAULT_FIELD_SIZE, DEFAULT_CUT)
    return formats


def pick_field(course_rows: pd.DataFrame, size: int) -> pd.Series:
    """
    The ``size`` players most likely to enter: those with past starts at the course,
    then the rest, each by current form. Returns a boolean mask over ``course_rows``.
    """
    order = course_rows.assign(_played=course_rows["course_appearances"] > 0).sort_values(
        ["_played", "sg_total_last_10", "player_key"], ascending=[False, False, True]
    )
    return course_rows.index.isin(order.index[:size])


def score_field(
    models: Dict[str, Any], field: pd.DataFrame, events: pd.DataFrame, sim_params: Dict[str, float],
    features: List[str] = ALL_FEATURES, n_sims: int = DEFAULT_SIMS,
) -> pd.DataFrame:
    """
    Score feature rows from ``build_field``: the course fit model's prediction, then the
    outcome probabilities from simulating each course's event. Players outside a course's
    field get probabilities as if they had replaced its weakest entrant.

    ``predicted_sg`` is the model's strokes gained at the course, which mostly reflects
    how good the player is. ``course_fit`` is that minus the player's own mean prediction
    across the courses scored, so it says how much more the course suits them than their
    usual level. Every player is scored at the same courses, so the means are comparable.
    """
    scored = field.rename(columns={"player": "player_name"}).assign(
        player_id=field["player_key"].astype(int).astype(str),
        predicted_sg=models["course_fit_model"].predict(field[features]),
        make_cut_prob=np.nan, top_10_prob=np.nan, win_prob=np.nan, in_field=False,
    )
    params = SimParams(sim_params["tau"], sim_params["sigma"])
    formats = course_formats(events, sorted(scored["course_id"].unique()))
    for i, (course_id, rows) in enumerate(scored.groupby("course_id", sort=True)):
        size, cut = formats[course_id]
        in_field = pick_field(rows, size)
        entrants, outsiders = rows[in_field], rows[~in_field]
        sims = simulate_event(entrants["predicted_sg"].to_numpy(), params, cut, n_sims=n_sims, seed=SEED + i)
        probs = ["make_cut_prob", "top_10_prob", "win_prob"]
        scored.loc[entrants.index, probs] = np.column_stack([sims.make_cut, sims.top_10, sims.win])
        scored.loc[entrants.index, "in_field"] = True
        if len(outsiders):
            out = outsider_probs(sims, outsiders["predicted_sg"].to_numpy(), params, seed=SEED + 1000 + i)
            scored.loc[outsiders.index, probs] = np.column_stack([out["make_cut"], out["top_10"], out["win"]])

    scored["course_fit"] = scored["predicted_sg"] - scored.groupby("player_id")["predicted_sg"].transform("mean")
    by_course = scored.groupby("course_id")
    scored["predicted_rank"] = by_course["predicted_sg"].rank(ascending=False, method="first").astype(int)
    scored["course_fit_rank"] = by_course["course_fit"].rank(ascending=False, method="first").astype(int)
    cols = ["player_id", "player_name", "course_id", *SCORE_COLUMNS, "predicted_rank", "course_fit_rank", *features]
    return scored[cols].sort_values(["course_id", "predicted_rank"]).reset_index(drop=True)


def write_serving_tables(
    models: Dict[str, Any],
    events: pd.DataFrame,
    courses: pd.DataFrame,
    out_dir: Path,
    sim_params: Dict[str, float],
    season: int | None = None,
    course_names: pd.DataFrame | None = None,
    metrics: pd.DataFrame | None = None,
    n_sims: int = DEFAULT_SIMS,
) -> Dict[str, Path]:
    """
    Write the tables the API reads: players, courses and every player scored at every course.

    ``events`` must already have form features (see ``engineer``). ``season`` picks the
    active players and defaults to the latest season in ``events``. ``course_names``
    holds ``course_id`` and ``course_name`` (default: the curated course CSV).
    """
    season = int(events["season"].max()) if season is None else season
    field = build_field(events, courses, courses["course_id"], season=season)
    scores = score_field(models, field, events, sim_params, n_sims=n_sims)

    # Form features are the same at every course, so any one row per player will do.
    players = (
        field.drop_duplicates("player_key")
        .assign(player_id=lambda d: d["player_key"].astype(int).astype(str), player_name=lambda d: d["player"])
        [PLAYER_COLUMNS]
        .sort_values(["player_name", "player_id"])
    )
    if course_names is None:
        course_names = pd.read_csv(ROOT / COURSES_CSV, usecols=["course_id", "course_name"])
    course_table = courses.merge(course_names, on="course_id", how="left")
    course_table["course_name"] = course_table["course_name"].fillna(course_table["course_id"])
    course_table = course_table[["course_id", "course_name", *[c for c in courses.columns if c != "course_id"]]]

    out_dir = Path(out_dir)
    paths = {
        "players": _write_atomic(out_dir / "players.csv", lambda p: players.to_csv(p, index=False)),
        "courses": _write_atomic(out_dir / "courses.csv", lambda p: course_table.to_csv(p, index=False)),
        "field_scores": _write_atomic(out_dir / "field_scores.csv", lambda p: scores.to_csv(p, index=False)),
    }
    if metrics is not None:
        payload = {
            "test_season": TEST_SEASON,
            "models": json.loads(metrics.reset_index().to_json(orient="records")),
        }
        paths["metrics"] = _write_atomic(
            out_dir / "model_metrics.json", lambda p: p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        )
    return paths


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "models", help="output directory (default: models/)")
    parser.add_argument("--version", default=f"{date.today():%Y%m%d}-xgb", help="model_version written to each manifest")
    parser.add_argument("--skip-eval", action="store_true", help=f"don't score on the {TEST_SEASON} season first")
    parser.add_argument("--data-out", type=Path, default=ROOT / "data" / "processed",
                        help="where to write the tables the API serves (default: data/processed/)")
    parser.add_argument("--skip-tables", action="store_true", help="write the models only, not the serving tables")
    args = parser.parse_args(argv)

    events, courses, model_df = load_model_table()
    print(f"Model table: {len(model_df):,} rows, {len(ALL_FEATURES)} features, "
          f"seasons {model_df['season'].min()}-{model_df['season'].max()}")

    metrics = None
    if not args.skip_eval:
        train, test = split_by_season(model_df)
        metrics = evaluate(train, test, events)
        print(f"\nTrained on seasons before {TEST_SEASON}, scored on {TEST_SEASON}:")
        print(metrics.round(4).to_string())

    models = fit_final(model_df)
    paths = save_all(models, args.out, args.version)
    sim_params = fit_sim_params(model_df, events)
    paths.append(save_sim_params(sim_params, args.out, args.version))
    print(f"\nRefit on all seasons and wrote ({args.version}):")
    for p in paths:
        print(f"  {p.name}")
    print(f"  simulation: tau={sim_params['tau']}, sigma={sim_params['sigma']}, "
          f"replacement SG={sim_params['replacement_mu']:.3f}")

    if not args.skip_tables:
        tables = write_serving_tables(models, events, courses, args.data_out, sim_params, metrics=metrics)
        print(f"\nWrote the serving tables to {args.data_out}:")
        for name, p in tables.items():
            rows = "" if p.suffix == ".json" else f" ({len(pd.read_csv(p)):,} rows)"
            print(f"  {p.name}{rows}")


if __name__ == "__main__":
    main()
