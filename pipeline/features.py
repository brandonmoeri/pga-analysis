"""
Data loading and feature engineering, shared by the analysis notebook and the
training script so that the models the API loads are built from the same
features the notebook evaluates.

Every form and course-history feature uses ``shift(1)``, so an event never sees
its own result.
"""

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
KAGGLE_CSV = Path("data/raw/kaggle/ASA All PGA Raw Data - Tourn Level.csv")
COURSES_CSV = Path("data/raw/courses/course_characteristics.csv")

TEST_SEASON = 2022
MIN_PRIOR_EVENTS = 5
MIN_FIELD_EVENTS = 20

SG_COLS = ["sg_total", "sg_ott", "sg_app", "sg_arg", "sg_putt"]

# Kaggle course name -> course_id in course_characteristics.csv. The two files
# spell names differently, so an exact join silently matches nothing.
COURSE_ALIASES = {
    "Augusta National Golf Club": "Augusta National",
    "Bay Hill": "Bay Hill Club",
    "Colonial": "Colonial CC",
    "Congaree Golf Club": "Congaree GC",
    "East Lake Golf Club": "East Lake GC",
    "Harbour Town Golf Links": "Harbour Town GL",
    "Muirfield Village Golf Club": "Muirfield Village",
    "Olympia Fields Country Club": "Olympia Fields (North)",
    "PGA National": "PGA National (Champion)",
    "Pebble Beach Resort": "Pebble Beach GL",
    "Quail Hollow Club": "Quail Hollow",
    "Riviera Country Club": "Riviera CC",
    "Sedgefield Country Club": "Sedgefield CC",
    "Sherwood CC": "Sherwood CC",
    "Silverado Resort": "Silverado Resort (North)",
    "Southern Hills Country Club": "Southern Hills CC",
    "TPC Craig Ranch": "TPC Craig Ranch",
    "TPC River Highlands": "TPC River Highlands",
    "TPC San Antonio": "TPC San Antonio (Oaks)",
    "TPC Sawgrass": "TPC Sawgrass",
    "TPC Scottsdale": "TPC Scottsdale",
    "TPC Southwind": "TPC Southwind",
    "TPC Twin Cities": "TPC Twin Cities",
    "Torrey Pines South": "Torrey Pines (South)",
    "Waialae CC": "Waialae CC",
}

COURSE_FEATURES = [
    "yardage", "par", "fairway_width_avg", "green_size_avg", "rough_severity",
    "hazard_count", "elevation_change", "slope_rating", "course_rating",
]
FORM_FEATURES = [f"{c}_last_10" for c in SG_COLS] + ["sg_total_last_5", "sg_total_momentum", "prior_events"]
HISTORY_FEATURES = ["course_avg_sg", "course_appearances"]
INTERACTIONS = ["ott_x_length", "ott_x_tight_fairways", "app_x_small_greens", "arg_x_rough", "putt_x_small_greens"]
ALL_FEATURES = FORM_FEATURES + HISTORY_FEATURES + COURSE_FEATURES + INTERACTIONS

# Binary targets for the outcome models, added by add_outcome_targets.
OUTCOME_TARGETS = ["made_cut", "top_10", "win"]


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

def load_events(root: Path = ROOT) -> pd.DataFrame:
    """Player-events with strokes gained, in player/date order, with course_id mapped where curated."""
    raw = pd.read_csv(
        root / KAGGLE_CSV,
        usecols=[
            "player id", "Player_initial_last", "player", "tournament id", "course", "date", "season",
            "made_cut", "pos", "no_cut", *SG_COLS,
        ],
        parse_dates=["date"],
    ).rename(columns={"player id": "player_key", "tournament id": "event"})

    raw["player"] = raw["Player_initial_last"].fillna(raw["player"]).fillna("Player " + raw["player_key"].astype(str))
    events = raw.dropna(subset=SG_COLS).sort_values(["player_key", "date"]).reset_index(drop=True)
    events["course_id"] = events["course"].str.split(" - ").str[0].map(COURSE_ALIASES)
    return events


def load_courses(root: Path = ROOT) -> pd.DataFrame:
    return pd.read_csv(root / COURSES_CSV).drop(columns="course_name")


# ----------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------

def add_form_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add rolling form from events strictly before each row. Expects player/date order."""
    df = df.copy()
    grouped = df.groupby("player_key")

    for col in SG_COLS:
        df[f"{col}_last_10"] = grouped[col].transform(
            lambda s: s.shift(1).rolling(10, min_periods=MIN_PRIOR_EVENTS).mean()
        )
    df["sg_total_last_5"] = grouped["sg_total"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=3).mean()
    )
    df["sg_total_momentum"] = df["sg_total_last_5"] - df["sg_total_last_10"]
    df["prior_events"] = grouped.cumcount()
    return df


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add each player's record at the course from earlier visits. Expects player/date order.

    Groups by ``course_id``, as ``build_field`` does, so a course whose Kaggle name
    changes between seasons keeps one history. Uncurated courses fall back to the
    Kaggle name; they never reach the model table.
    """
    df = df.copy()
    course_key = df["course_id"].fillna(df["course"])
    by_course = df.groupby([df["player_key"], course_key])
    df["course_avg_sg"] = by_course["sg_total"].transform(lambda s: s.shift(1).expanding().mean())
    df["course_appearances"] = by_course.cumcount()
    return df


def add_course_features(df: pd.DataFrame, courses: pd.DataFrame) -> pd.DataFrame:
    """Join curated course data and add player-skill x course interactions."""
    df = df.merge(courses, on="course_id", how="inner")
    z = {c: (df[c] - courses[c].mean()) / courses[c].std() for c in COURSE_FEATURES}
    df["ott_x_length"] = df["sg_ott_last_10"] * z["yardage"]
    df["ott_x_tight_fairways"] = df["sg_ott_last_10"] * -z["fairway_width_avg"]
    df["app_x_small_greens"] = df["sg_app_last_10"] * -z["green_size_avg"]
    df["arg_x_rough"] = df["sg_arg_last_10"] * z["rough_severity"]
    df["putt_x_small_greens"] = df["sg_putt_last_10"] * -z["green_size_avg"]
    return df


def add_outcome_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Binary finish targets. ``pos`` is missing for players who missed the cut."""
    df = df.copy()
    df["made_cut"] = df["made_cut"].astype(int)
    df["top_10"] = (df["pos"] <= 10).astype(int)
    df["win"] = (df["pos"] == 1).astype(int)
    return df


def engineer(events: pd.DataFrame) -> pd.DataFrame:
    """Form and course-history features for every event."""
    return add_history_features(add_form_features(events))


def build_model_table(events: pd.DataFrame, courses: pd.DataFrame) -> pd.DataFrame:
    """Modelling rows: engineered events with enough prior form, at curated courses."""
    eligible = events[events["prior_events"] >= MIN_PRIOR_EVENTS].dropna(subset=["course_id"])
    return add_outcome_targets(add_course_features(eligible, courses))


def split_by_season(model_df: pd.DataFrame, test_season: int = TEST_SEASON) -> tuple[pd.DataFrame, pd.DataFrame]:
    return model_df[model_df["season"] < test_season], model_df[model_df["season"] == test_season]


# ----------------------------------------------------------------------------
# Inference rows
# ----------------------------------------------------------------------------

def build_field(
    events: pd.DataFrame,
    courses: pd.DataFrame,
    course_ids: Iterable[str],
    season: int = TEST_SEASON,
    min_events: int = MIN_FIELD_EVENTS,
) -> pd.DataFrame:
    """
    Feature rows for every player active in ``season`` at every course in ``course_ids``,
    using each player's form going into their next event.

    ``events`` must already have form features (see ``engineer``).
    """
    recent = events[events["season"] == season].groupby("player_key")["player"].last()

    # A placeholder row after each player's last event gives their form going into the next one.
    next_event = (
        events[events["player_key"].isin(recent.index)]
        .groupby("player_key", as_index=False)
        .last()
        .assign(**{col: np.nan for col in SG_COLS})
    )
    history = pd.concat([events[["player_key", "date", *SG_COLS]], next_event[["player_key", "date", *SG_COLS]]])
    # tail(1), not last(): last() skips NaNs per column, so a missing feature on the
    # placeholder row would silently take the value from the previous event.
    form_now = (
        add_form_features(history.sort_values("player_key", kind="stable"))
        .groupby("player_key").tail(1)
        .set_index("player_key")
    )
    form_now = form_now[form_now.index.isin(recent.index) & (form_now["prior_events"] >= min_events)].reset_index()

    course_history = (
        events.dropna(subset=["course_id"])
        .groupby(["player_key", "course_id"], as_index=False)
        .agg(course_avg_sg=("sg_total", "mean"), course_appearances=("sg_total", "size"))
    )

    field = form_now[["player_key", *FORM_FEATURES]].merge(pd.DataFrame({"course_id": list(course_ids)}), how="cross")
    field = add_course_features(field.merge(course_history, on=["player_key", "course_id"], how="left"), courses)
    field["course_appearances"] = field["course_appearances"].fillna(0)
    field["player"] = field["player_key"].map(recent)
    return field


def load_model_table(root: Optional[Path] = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convenience: (engineered events, courses, model table)."""
    root = root or ROOT
    courses = load_courses(root)
    events = engineer(load_events(root))
    return events, courses, build_model_table(events, courses)
