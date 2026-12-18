"""
Course fit predictions, read from the scores `python -m pipeline.train` precomputes.
"""

import logging
from typing import Dict, List, Optional

import numpy as np

from backend.app.services.data import DataService
from backend.app.utils.model_loader import ModelCache

logger = logging.getLogger(__name__)

# Placeholder: the API reports a confidence, but none is defined for these models yet.
FIT_CONFIDENCE = 0.72


class CourseFitService:
    """Handle course fit predictions."""

    @classmethod
    def predict_player_course_fit(cls, player_id: str, course_id: str) -> Optional[Dict]:
        """
        Predicted strokes gained for a player at a course, or None if the player
        isn't scored there. Raises DataUnavailableError if the scores aren't built.
        """
        row = DataService.get_score(player_id, course_id)
        if row is None:
            return None
        fit_score = float(row["fit_score"])
        return {
            "player_id": str(player_id),
            "player_name": row["player_name"],
            "course_id": course_id,
            "fit_score": fit_score,
            "confidence": FIT_CONFIDENCE,
            "interpretation": "Higher is better" if fit_score > 0 else "Lower than average",
        }

    @classmethod
    def get_feature_importance(cls, top_n: int = 15) -> Optional[List[Dict]]:
        """The course fit model's top features by gain, with their names."""
        model = ModelCache.get_model("course_fit")
        names = ModelCache.get_feature_names("course_fit")
        if model is None or names is None or not hasattr(model, "feature_importances_"):
            logger.warning("Cannot extract feature importance")
            return None

        importances = np.asarray(model.feature_importances_, dtype=float)
        top = np.argsort(importances)[::-1][:top_n]
        return [
            {"rank": rank, "feature": names[idx], "importance": float(importances[idx])}
            for rank, idx in enumerate(top, 1)
        ]
