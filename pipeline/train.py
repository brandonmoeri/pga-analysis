"""
Train the models the API loads, from the same features the notebook evaluates.

    python -m pipeline.train            # writes models/*.pkl and models/*.meta.json
    python -m pipeline.train --out DIR  # somewhere else

Each model is scored on the held-out TEST_SEASON first, then refit on every
season (as the notebook's final model is) and written with ``save_model``, so
each .pkl gets a manifest listing exactly the features it was trained on.

Models written:
  course_fit_model   XGBRegressor on sg_total (the notebook's "XGBoost: all features")
  outcome_made_cut   XGBClassifier, trained on events that have a cut
  outcome_top_10     XGBClassifier, finish position 10 or better (ties included)
  outcome_win        XGBClassifier, finish position 1
"""

import argparse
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
from pipeline.features import ALL_FEATURES, TEST_SEASON, load_model_table, split_by_season  # noqa: E402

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


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "models", help="output directory (default: models/)")
    parser.add_argument("--version", default=f"{date.today():%Y%m%d}-xgb", help="model_version written to each manifest")
    parser.add_argument("--skip-eval", action="store_true", help=f"don't score on the {TEST_SEASON} season first")
    args = parser.parse_args(argv)

    _, _, model_df = load_model_table()
    print(f"Model table: {len(model_df):,} rows, {len(ALL_FEATURES)} features, "
          f"seasons {model_df['season'].min()}-{model_df['season'].max()}")

    if not args.skip_eval:
        train, test = split_by_season(model_df)
        print(f"\nTrained on seasons before {TEST_SEASON}, scored on {TEST_SEASON}:")
        print(evaluate(train, test).round(4).to_string())

    paths = save_all(fit_final(model_df), args.out, args.version)
    print(f"\nRefit on all seasons and wrote {len(paths)} models ({args.version}):")
    for p in paths:
        print(f"  {p.with_suffix('').with_suffix('.pkl').name} + {p.name}")


if __name__ == "__main__":
    main()
