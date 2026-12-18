"""
Train the models the API loads, from the same features the notebook evaluates.

    python -m pipeline.train            # writes models/*.pkl and models/*.meta.json
    python -m pipeline.train --out DIR  # somewhere else

Each model is scored on the held-out TEST_SEASON first, then refit on every
season (as the notebook's final model is) and written with ``save_model``, so
each .pkl gets a manifest listing exactly the features it was trained on.

It also writes the tables the API serves from (``--data-out``, default data/processed/):
  players.csv        one row per player in the field: player_id (the Kaggle player key), name, form
  courses.csv        the curated courses, with names and characteristics
  field_scores.csv   every player at every course, scored by all four models, with the features
  model_metrics.json the held-out scores from evaluation (not written with --skip-eval)

Models written:
  course_fit_model   XGBRegressor on sg_total (the notebook's "XGBoost: all features")
  outcome_made_cut   XGBClassifier, trained on events that have a cut
  outcome_top_10     XGBClassifier, finish position 10 or better (ties included)
  outcome_win        XGBClassifier, finish position 1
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
    ALL_FEATURES, COURSES_CSV, SG_COLS, TEST_SEASON, build_field, load_model_table, split_by_season,
)

SEED = 42
XGB_PARAMS = dict(
    n_estimators=300, max_depth=3, learning_rate=0.03,
    subsample=0.8, colsample_bytree=0.8, random_state=SEED,
)


def _made_cut_rows(df: pd.DataFrame) -> pd.DataFrame:
    # In no-cut events everyone "makes the cut", which says nothing about the player.
    return df[df["no_cut"] == 0]


# name -> (target, estimator factory, row filter)
MODEL_SPECS: Dict[str, tuple[str, Callable[[], Any], Callable[[pd.DataFrame], pd.DataFrame]]] = {
    "course_fit_model": ("sg_total", lambda: xgb.XGBRegressor(**XGB_PARAMS), lambda df: df),
    "outcome_made_cut": ("made_cut", lambda: xgb.XGBClassifier(**XGB_PARAMS), _made_cut_rows),
    "outcome_top_10": ("top_10", lambda: xgb.XGBClassifier(**XGB_PARAMS), lambda df: df),
    "outcome_win": ("win", lambda: xgb.XGBClassifier(**XGB_PARAMS), lambda df: df),
}


def evaluate(train: pd.DataFrame, test: pd.DataFrame, features: List[str] = ALL_FEATURES) -> pd.DataFrame:
    """Fit each model on ``train`` and score it on ``test`` against a training-mean baseline."""
    rows = []
    for name, (target, make, rows_for) in MODEL_SPECS.items():
        tr, te = rows_for(train), rows_for(test)
        model = make().fit(tr[features], tr[target])
        y = te[target].to_numpy()
        base = np.full(len(te), tr[target].mean())
        if isinstance(model, xgb.XGBClassifier):
            pred = model.predict_proba(te[features])[:, 1]
            rows.append({
                "model": name, "target": target, "test rows": len(te), "positive rate": y.mean(),
                "metric": "Brier", "score": brier_score_loss(y, pred), "baseline": brier_score_loss(y, base),
                "ROC AUC": roc_auc_score(y, pred) if 0 < y.sum() < len(y) else np.nan,
            })
        else:
            pred = model.predict(te[features])
            rows.append({
                "model": name, "target": target, "test rows": len(te), "positive rate": np.nan,
                "metric": "RMSE", "score": np.sqrt(mean_squared_error(y, pred)),
                "baseline": np.sqrt(mean_squared_error(y, base)), "ROC AUC": np.nan,
            })
    return pd.DataFrame(rows).set_index("model")


def fit_final(model_df: pd.DataFrame, features: List[str] = ALL_FEATURES) -> Dict[str, Any]:
    """Fit every model on all seasons."""
    models = {}
    for name, (target, make, rows_for) in MODEL_SPECS.items():
        rows = rows_for(model_df)
        models[name] = make().fit(rows[features], rows[target])
    return models


def save_all(models: Dict[str, Any], out_dir: Path, model_version: str, features: List[str] = ALL_FEATURES) -> List[Path]:
    return [save_model(model, out_dir / f"{name}.pkl", features, model_version) for name, model in models.items()]


# Columns of the serving tables, besides the features.
SCORE_COLUMNS = ["fit_score", "make_cut_prob", "top_10_prob", "win_prob"]
PLAYER_COLUMNS = ["player_id", "player_name", *[f"{c}_last_10" for c in SG_COLS], "prior_events"]


def _write_atomic(path: Path, write: Callable[[Path], None]) -> Path:
    """Write via a temporary file and rename it, so a running API never reads half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    tmp.replace(path)
    return path


def score_field(models: Dict[str, Any], field: pd.DataFrame, features: List[str] = ALL_FEATURES) -> pd.DataFrame:
    """Score feature rows from ``build_field`` with every model."""
    X = field[features]
    scored = field.rename(columns={"player": "player_name"}).assign(
        player_id=field["player_key"].astype(int).astype(str),
        fit_score=models["course_fit_model"].predict(X),
        make_cut_prob=models["outcome_made_cut"].predict_proba(X)[:, 1],
        top_10_prob=models["outcome_top_10"].predict_proba(X)[:, 1],
        win_prob=models["outcome_win"].predict_proba(X)[:, 1],
    )
    scored["fit_rank"] = scored.groupby("course_id")["fit_score"].rank(ascending=False, method="first").astype(int)
    cols = ["player_id", "player_name", "course_id", *SCORE_COLUMNS, "fit_rank", *features]
    return scored[cols].sort_values(["course_id", "fit_rank"]).reset_index(drop=True)


def write_serving_tables(
    models: Dict[str, Any],
    events: pd.DataFrame,
    courses: pd.DataFrame,
    out_dir: Path,
    season: int | None = None,
    course_names: pd.DataFrame | None = None,
    metrics: pd.DataFrame | None = None,
) -> Dict[str, Path]:
    """
    Write the tables the API reads: players, courses and every player scored at every course.

    ``events`` must already have form features (see ``engineer``). ``season`` picks the
    active players and defaults to the latest season in ``events``. ``course_names``
    holds ``course_id`` and ``course_name`` (default: the curated course CSV).
    """
    season = int(events["season"].max()) if season is None else season
    field = build_field(events, courses, courses["course_id"], season=season)
    scores = score_field(models, field)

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
        metrics = evaluate(train, test)
        print(f"\nTrained on seasons before {TEST_SEASON}, scored on {TEST_SEASON}:")
        print(metrics.round(4).to_string())

    models = fit_final(model_df)
    paths = save_all(models, args.out, args.version)
    print(f"\nRefit on all seasons and wrote {len(paths)} models ({args.version}):")
    for p in paths:
        print(f"  {p.with_suffix('').with_suffix('.pkl').name} + {p.name}")

    if not args.skip_tables:
        tables = write_serving_tables(models, events, courses, args.data_out, metrics=metrics)
        print(f"\nWrote the serving tables to {args.data_out}:")
        for name, p in tables.items():
            rows = "" if p.suffix == ".json" else f" ({len(pd.read_csv(p)):,} rows)"
            print(f"  {p.name}{rows}")


if __name__ == "__main__":
    main()
