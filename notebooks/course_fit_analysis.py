# %% [markdown]
# # Course fit analysis
#
# **Question:** once you know a player's recent form, do course characteristics
# help predict how they will play at a given course?
#
# Run it cell by cell in VS Code (the `# %%` markers) or as a plain script from
# anywhere in the repo. It needs the Kaggle CSV in
# `data/raw/kaggle/` (see the README), the curated course CSV, and the packages
# in `requirements.txt`. It does not read or write anything in `models/`.
#
# Data loading and features come from `pipeline/features.py`, which
# `python -m pipeline.train` also uses to build the models the API serves, so
# the two use the same features.
#
# - **Target:** `sg_total`, strokes gained per round relative to the field.
# - **Validation:** train on 2015-2021, test on the 2022 season.
# - **Leakage:** every form feature uses `shift(1)`, so an event never sees itself.

# %%
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

start = Path(__file__).parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [start, *start.parents] if (p / "pipeline").is_dir())
sys.path.insert(0, str(ROOT))

from pipeline.features import (
    ALL_FEATURES, COURSE_FEATURES, FORM_FEATURES, HISTORY_FEATURES, INTERACTIONS, TEST_SEASON,
    build_field, build_model_table, engineer, load_courses, load_events, split_by_season,
)
from pipeline.train import SEED, XGB_PARAMS

SHOWCASE_COURSES = ["Augusta National", "Pebble Beach GL", "TPC Sawgrass"]

# %% [markdown]
# ## 1. Load data
#
# Rows without strokes gained are dropped. Form is computed on every remaining
# event; only the modelling table is limited to courses with curated data.

# %%
events = load_events(ROOT)
courses = load_courses(ROOT)

print(f"{len(events):,} player-events, {events['player_key'].nunique()} players, "
      f"seasons {events['season'].min()}-{events['season'].max()}")
print(f"{events['course_id'].notna().mean():.0%} of events map to one of "
      f"{events['course_id'].nunique()} curated courses")

# %% [markdown]
# ## 2. Engineer features
#
# See `pipeline/features.py`: rolling form over the last 5 and 10 events, the
# player's record at the course, the curated course attributes, and five
# player-skill x course interactions.

# %%
events = engineer(events)
model_df = build_model_table(events, courses)
train, test = split_by_season(model_df)

print(f"Train: {len(train):,} rows ({train['season'].min()}-{train['season'].max()})")
print(f"Test:  {len(test):,} rows ({TEST_SEASON})")

# %% [markdown]
# ## 3. Does course information add signal?
#
# Every model is scored on the same 2022 rows. Compare each one to the baseline
# of predicting the training mean. The R² is low by nature: a single event is
# mostly noise, even for the best player in the world.

# %%
LGB_PARAMS = dict(
    n_estimators=300, max_depth=3, num_leaves=8, learning_rate=0.03,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1,
)


def score(name: str, predictions: np.ndarray) -> dict:
    y = test["sg_total"]
    rank_corr = np.nan
    if np.ptp(predictions) > 0:
        scored = test.assign(pred=predictions)
        rank_corr = np.mean([g["pred"].corr(g["sg_total"], method="spearman") for _, g in scored.groupby("event")])
    return {
        "model": name,
        "RMSE": np.sqrt(mean_squared_error(y, predictions)),
        "MAE": mean_absolute_error(y, predictions),
        "R²": r2_score(y, predictions),
        "event rank corr": rank_corr,
    }


def fit(features: list[str], model) -> np.ndarray:
    model.fit(train[features], train["sg_total"])
    return model.predict(test[features])


xgb_full = xgb.XGBRegressor(**XGB_PARAMS)
lgb_full = lgb.LGBMRegressor(**LGB_PARAMS)
baseline = np.full(len(test), train["sg_total"].mean())

predictions = {
    "Baseline (training mean)": baseline,
    "XGBoost: form": fit(FORM_FEATURES, xgb.XGBRegressor(**XGB_PARAMS)),
    "XGBoost: form + course history": fit(FORM_FEATURES + HISTORY_FEATURES, xgb.XGBRegressor(**XGB_PARAMS)),
    "XGBoost: all features": fit(ALL_FEATURES, xgb_full),
    "LightGBM: all features": fit(ALL_FEATURES, lgb_full),
}
results = pd.DataFrame([score(name, pred) for name, pred in predictions.items()]).set_index("model")

print(results.round(4).to_string())

# %% [markdown]
# ### Is the course gain distinguishable from zero?
#
# Rows within an event share conditions, so they are not independent. Resample
# whole test events with replacement and recompute the RMSE gain of the
# all-features model over the form-only model each time. The 95% interval is
# the 2.5th to 97.5th percentile of those gains.

# %%
N_BOOTSTRAP = 2000

sq_err = pd.DataFrame({
    "event": test["event"].to_numpy(),
    "form": (test["sg_total"].to_numpy() - predictions["XGBoost: form"]) ** 2,
    "all": (test["sg_total"].to_numpy() - predictions["XGBoost: all features"]) ** 2,
})
per_event = sq_err.groupby("event").agg(n=("form", "size"), form=("form", "sum"), all=("all", "sum"))

rng = np.random.default_rng(SEED)
draws = rng.integers(0, len(per_event), size=(N_BOOTSTRAP, len(per_event)))
n, sse_form, sse_all = (per_event[c].to_numpy()[draws].sum(axis=1) for c in ["n", "form", "all"])
gains = np.sqrt(sse_form / n) - np.sqrt(sse_all / n)

point_gain = results.loc["XGBoost: form", "RMSE"] - results.loc["XGBoost: all features", "RMSE"]
low, high = np.percentile(gains, [2.5, 97.5])
print(f"RMSE gain from course features: {point_gain:.3f} "
      f"(95% event-level bootstrap interval {low:.3f} to {high:.3f}, "
      f"{len(per_event)} events, {N_BOOTSTRAP} resamples)")

# %% [markdown]
# ## 4. Which features matter?
#
# Mean absolute SHAP value on the test season, in strokes gained.

# %%
sample = test[ALL_FEATURES].sample(min(1000, len(test)), random_state=SEED)
shap_values = shap.TreeExplainer(xgb_full).shap_values(sample)

importance = (
    pd.Series(np.abs(shap_values).mean(axis=0), index=ALL_FEATURES, name="mean |SHAP|")
    .sort_values(ascending=False)
)
print(importance.head(15).round(4).to_string())

group_share = pd.Series({
    "form": importance[FORM_FEATURES].sum(),
    "course history": importance[HISTORY_FEATURES].sum(),
    "course characteristics": importance[COURSE_FEATURES].sum(),
    "skill x course interactions": importance[INTERACTIONS].sum(),
}) / importance.sum()
print("\nShare of total SHAP attribution:")
print(group_share.round(3).to_string())

# %% [markdown]
# ## 5. Score the field at every course
#
# A placeholder row after each player's last event gives their form going into
# the next one. **Fit** is a player's prediction at a course minus their own
# average prediction across the modelled courses, so it isolates the course
# effect from how good the player is overall.

# %%
xgb_final = xgb.XGBRegressor(**XGB_PARAMS).fit(model_df[ALL_FEATURES], model_df["sg_total"])

field = build_field(events, courses, model_df["course_id"].unique())
field["predicted_sg"] = xgb_final.predict(field[ALL_FEATURES])
field["fit"] = field["predicted_sg"] - field.groupby("player_key")["predicted_sg"].transform("mean")

print(f"Scored {field['player_key'].nunique()} players at {field['course_id'].nunique()} courses")

# %%
for course_id in SHOWCASE_COURSES:
    best = field[field["course_id"] == course_id].nlargest(5, "predicted_sg")
    print(f"\n{course_id}: top 5 by predicted strokes gained")
    print(best[["player", "predicted_sg", "fit", "course_appearances"]].round(3).to_string(index=False))

# %% [markdown]
# ## 6. Player and course views

# %%
top_player = field.groupby("player")["predicted_sg"].mean().idxmax()
player_view = field[field["player"] == top_player].sort_values("fit", ascending=False)
print(f"{top_player}: best and worst course fits")
print(pd.concat([player_view.head(3), player_view.tail(3)])[["course_id", "predicted_sg", "fit"]].round(3).to_string(index=False))

course_view = (
    model_df.groupby("course_id")
    .agg(events=("event", "nunique"), rows=("sg_total", "size"), spread_of_results=("sg_total", "std"))
    .join(field.groupby("course_id").agg(mean_fit=("fit", "mean"), spread_of_fit=("fit", "std")))
    .sort_values("spread_of_fit", ascending=False)
)
print("\nCourses that separate players most by fit:")
print(course_view.head(10).round(3).to_string())
