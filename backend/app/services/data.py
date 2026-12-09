"""
Data service for loading and caching player/course/tournament data.
"""

import pandas as pd
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple
from backend.app.config import settings

logger = logging.getLogger(__name__)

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
    def _load_csv(cls, filename: str, label: str) -> Optional[pd.DataFrame]:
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
            df = pd.read_csv(path)
        except Exception as e:
            logger.error(f"Error loading {label}: {e}")
            return None
        cls._cache[path] = (mtime, df)
        logger.info(f"Loaded {label}: {len(df)} rows")
        return df

    @classmethod
    def clear_cache(cls) -> None:
        cls._cache.clear()

    @classmethod
    def load_player_stats(cls) -> Optional[pd.DataFrame]:
        """Load processed player statistics."""
        return cls._load_csv("player_stats.csv", "player stats")

    @classmethod
    def load_course_features(cls) -> Optional[pd.DataFrame]:
        """Load processed course features."""
        return cls._load_csv("course_features.csv", "course features")

    @classmethod
    def load_tournament_results(cls) -> Optional[pd.DataFrame]:
        """Load tournament results."""
        return cls._load_csv("tournament_results.csv", "tournament results")

    @classmethod
    def get_all_data(cls) -> Dict[str, Optional[pd.DataFrame]]:
        """Load all required data."""
        return {
            "player_stats": cls.load_player_stats(),
            "course_features": cls.load_course_features(),
            "tournament_results": cls.load_tournament_results(),
        }
    
    @classmethod
    def get_player_stats_dict(cls) -> Dict:
        """Get player stats as dictionary for API response."""
        df = cls.load_player_stats()
        if df is not None:
            return {
                "count": len(df),
                "columns": list(df.columns),
                "sample": df.head(5).to_dict(orient='records') if len(df) > 0 else [],
            }
        return {"count": 0, "columns": [], "sample": []}
    
    @classmethod
    def get_course_features_dict(cls) -> Dict:
        """Get course features as dictionary for API response."""
        df = cls.load_course_features()
        if df is not None:
            return {
                "count": len(df),
                "columns": list(df.columns),
                "courses": df['course_id'].unique().tolist() if 'course_id' in df.columns else [],
            }
        return {"count": 0, "columns": [], "courses": []}

    @classmethod
    def player_exists(cls, player_id: str) -> bool:
        """Check if a player_id exists in the player stats data."""
        df = cls.load_player_stats()
        if df is None or "player_id" not in df.columns:
            raise DataUnavailableError("Player stats data is not available")
        return player_id in df["player_id"].values

    @classmethod
    def course_exists(cls, course_id: str) -> bool:
        """Check if a course_id exists in the course features data."""
        df = cls.load_course_features()
        if df is None or "course_id" not in df.columns:
            raise DataUnavailableError("Course features data is not available")
        return course_id in df["course_id"].values

    @classmethod
    def get_players_list(cls) -> list:
        """Return all player IDs, sorted by surname then initial."""
        df = cls.load_player_stats()
        if df is None or "player_id" not in df.columns:
            return []
        ids = df["player_id"].dropna().astype(str).unique().tolist()
        # IDs look like "S. Scheffler": sort by the surname, then the full ID.
        return sorted(ids, key=lambda pid: (pid.split(" ", 1)[-1].lower(), pid.lower()))

    @classmethod
    def get_courses_list(cls) -> list:
        """Return all courses as a list of dicts for the API."""
        df = cls.load_course_features()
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