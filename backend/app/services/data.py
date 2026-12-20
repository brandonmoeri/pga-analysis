"""
Data service for loading and caching player/course/tournament data.
"""

import pandas as pd
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from backend.app.config import settings

logger = logging.getLogger(__name__)

# IDs are read as strings: player_id is the Kaggle player key, which pandas
# would otherwise read as an int and never match a request's string ID.
ID_DTYPES = {"player_id": str, "course_id": str}


class DataUnavailableError(RuntimeError):
    """Raised when a lookup needs a data file that hasn't been generated."""


class DataService:
    """Handle data loading and caching."""

    # Resolved CSV path -> (mtime_ns, DataFrame). Keyed by path so changing
    # settings.data_path (e.g. in tests) never serves another directory's data,
    # and by mtime so regenerated CSVs are picked up without a restart.
    # Cached frames are shared between requests: treat them as read-only.
    _cache: Dict[Path, Tuple[int, pd.DataFrame]] = {}

    @classmethod
    def _load_csv(cls, filename: str, label: str, dtype: Optional[Dict[str, type]] = None) -> Optional[pd.DataFrame]:
        path = (settings.data_path / "processed" / filename).resolve()
        try:
            mtime = path.stat().st_mtime_ns
        except FileNotFoundError:
            cls._cache.pop(path, None)
            logger.warning(f"{label} not found at {path}")
            return None

        cached = cls._cache.get(path)
        if cached is not None and cached[0] == mtime:
            return cached[1]

        try:
            df = pd.read_csv(path, dtype=dtype)
        except Exception as e:
            logger.error(f"Error loading {label}: {e}")
            return None
        cls._cache[path] = (mtime, df)
        logger.info(f"Loaded {label}: {len(df)} rows")
        return df

    @classmethod
    def last_modified(cls, filename: str) -> Optional[str]:
        """When a processed file was last written, as ISO 8601, or None if it's missing."""
        path = settings.data_path / "processed" / filename
        try:
            return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
        except FileNotFoundError:
            return None

    @classmethod
    def clear_cache(cls) -> None:
        cls._cache.clear()

    @classmethod
    def _require(cls, filename: str, label: str, columns: Tuple[str, ...]) -> pd.DataFrame:
        """Load a table the API can't work without, or raise DataUnavailableError."""
        df = cls._load_csv(filename, label, ID_DTYPES)
        if df is None or not set(columns) <= set(df.columns):
            raise DataUnavailableError(f"{label} is not available; run `python -m pipeline.train`")
        return df

    # The tables below are written by `python -m pipeline.train`.

    @classmethod
    def load_players(cls) -> Optional[pd.DataFrame]:
        """One row per player in the field: player_id, player_name and recent form."""
        return cls._load_csv("players.csv", "players", ID_DTYPES)

    @classmethod
    def load_courses(cls) -> Optional[pd.DataFrame]:
        """The curated courses: course_id, course_name and characteristics."""
        return cls._load_csv("courses.csv", "courses", ID_DTYPES)

    @classmethod
    def load_field_scores(cls) -> Optional[pd.DataFrame]:
        """Every player at every course, scored by all four models, with the features."""
        return cls._load_csv("field_scores.csv", "field scores", ID_DTYPES)

    @classmethod
    def get_player_stats_dict(cls) -> Dict:
        """Summary of the players table for API responses."""
        df = cls.load_players()
        if df is not None:
            return {
                "count": len(df),
                "columns": list(df.columns),
                "sample": df.head(5).to_dict(orient="records") if len(df) > 0 else [],
            }
        return {"count": 0, "columns": [], "sample": []}

    @classmethod
    def get_course_features_dict(cls) -> Dict:
        """Summary of the courses table for API responses."""
        df = cls.load_courses()
        if df is not None:
            return {
                "count": len(df),
                "columns": list(df.columns),
                "courses": df["course_id"].unique().tolist() if "course_id" in df.columns else [],
            }
        return {"count": 0, "columns": [], "courses": []}

    @classmethod
    def player_exists(cls, player_id: str) -> bool:
        """Check if a player_id is in the players table."""
        df = cls._require("players.csv", "Player data", ("player_id",))
        return str(player_id) in df["player_id"].values

    @classmethod
    def course_exists(cls, course_id: str) -> bool:
        """Check if a course_id is in the courses table."""
        df = cls._require("courses.csv", "Course data", ("course_id",))
        return course_id in df["course_id"].values

    @classmethod
    def get_player(cls, player_id: str) -> Optional[Dict]:
        """A player's row from the players table, or None."""
        df = cls._require("players.csv", "Player data", ("player_id",))
        rows = df[df["player_id"] == str(player_id)]
        return _record(rows.iloc[0]) if len(rows) else None

    @classmethod
    def get_players_list(cls) -> List[Dict[str, str]]:
        """All players as {id, name}, sorted by surname, then name, then ID."""
        df = cls.load_players()
        if df is None or not {"player_id", "player_name"} <= set(df.columns):
            return []
        players = [
            {"id": str(pid), "name": str(name)}
            for pid, name in df[["player_id", "player_name"]].dropna().drop_duplicates().itertuples(index=False)
        ]
        # Names look like "S. Scheffler": sort by the surname. Two players can share
        # a name, so the ID breaks ties and keeps the order stable.
        return sorted(players, key=lambda p: (p["name"].split(" ", 1)[-1].lower(), p["name"].lower(), p["id"]))

    @classmethod
    def get_courses_list(cls) -> list:
        """Return all courses as a list of dicts for the API."""
        df = cls.load_courses()
        if df is None:
            return []
        courses = []
        for _, row in df.iterrows():
            course: Dict = {
                "id": str(row["course_id"]),
                "name": str(row.get("course_name", row["course_id"])),
            }
            if "par" in df.columns and pd.notna(row["par"]):
                course["par"] = int(row["par"])
            if "yardage" in df.columns and pd.notna(row["yardage"]):
                course["yards"] = int(row["yardage"])
            courses.append(course)
        return courses

    # ------------------------------------------------------------------
    # Field scores: precomputed predictions
    # ------------------------------------------------------------------

    @classmethod
    def _scores(cls) -> pd.DataFrame:
        return cls._require("field_scores.csv", "Field scores", SCORE_TABLE_COLUMNS)

    @classmethod
    def get_score(cls, player_id: str, course_id: str) -> Optional[Dict]:
        """The precomputed scores and features for a player at a course, or None."""
        df = cls._scores()
        rows = df[(df["player_id"] == str(player_id)) & (df["course_id"] == course_id)]
        return _record(rows.iloc[0]) if len(rows) else None

    @classmethod
    def get_course_field(cls, course_id: str, sort_by: str = "predicted_sg") -> pd.DataFrame:
        """
        Every scored player at a course, best first by ``sort_by``: ``predicted_sg``
        (expected to play well here) or ``course_fit`` (suits it more than their usual level).
        """
        if sort_by not in SORT_COLUMNS:
            raise ValueError(f"sort_by must be one of {SORT_COLUMNS}, not {sort_by!r}")
        df = cls._scores()
        return df[df["course_id"] == course_id].sort_values([sort_by, "player_id"], ascending=[False, True])

    @classmethod
    def get_field_player_ids(cls, course_ids: List[str]) -> List[str]:
        """Every player scored at any of the courses, in ID order."""
        df = cls._scores()
        return sorted(df.loc[df["course_id"].isin(course_ids), "player_id"].unique().tolist())

    @classmethod
    def get_player_scores(cls, player_id: str) -> pd.DataFrame:
        """A player's scores at every course, best course fit first."""
        df = cls._scores()
        return df[df["player_id"] == str(player_id)].sort_values("course_fit", ascending=False)

    @classmethod
    def get_course_fit_summary(cls, course_id: str) -> Optional[Dict]:
        """
        How a course's scored field spreads out, or None if the course isn't scored.

        ``course_fit_std`` is how much the course separates players by fit: a large
        spread means it suits some players far more than others. ``selectivity_rank``
        ranks it against every scored course, 1 being the largest spread.
        """
        df = cls._scores()
        summary = df.groupby("course_id").agg(
            players_analyzed=("player_id", "nunique"),
            mean_course_fit=("course_fit", "mean"),
            course_fit_std=("course_fit", "std"),
            mean_predicted_sg=("predicted_sg", "mean"),
            predicted_sg_std=("predicted_sg", "std"),
        )
        if course_id not in summary.index:
            return None
        summary["selectivity_rank"] = summary["course_fit_std"].rank(ascending=False, method="min")
        row = _record(summary.loc[course_id])
        row["players_analyzed"] = int(row["players_analyzed"])
        row["selectivity_rank"] = None if row["selectivity_rank"] is None else int(row["selectivity_rank"])
        return {"course_id": course_id, **row, "courses_ranked": len(summary)}


# Columns the services read from field_scores.csv, besides the model features.
SCORE_TABLE_COLUMNS = (
    "player_id", "player_name", "course_id", "predicted_sg", "course_fit", "make_cut_prob", "top_10_prob",
    "win_prob",
)

# Scores a course's field can be ranked by.
SORT_COLUMNS = ("predicted_sg", "course_fit")


def _record(row: pd.Series) -> Dict:
    """A row as a plain dict, with NaN as None."""
    return {k: (None if isinstance(v, float) and pd.isna(v) else (v.item() if hasattr(v, "item") else v))
            for k, v in row.items()}
