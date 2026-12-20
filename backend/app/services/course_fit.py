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
        A player's predicted strokes gained at a course and their course fit, or None if
        the player isn't scored there. Raises DataUnavailableError if the scores aren't built.

        ``predicted_sg`` answers "will they play well here?" and mostly reflects overall
        ability. ``course_fit`` is that minus the player's mean prediction across all
        courses: "does this course suit them more than their usual level?"
        """
        row = DataService.get_score(player_id, course_id)
        if row is None:
            return None
        predicted_sg = float(row["predicted_sg"])
        course_fit = float(row["course_fit"])
        return {
            "player_id": str(player_id),
            "player_name": row["player_name"],
            "course_id": course_id,
            "predicted_sg": predicted_sg,
            "course_fit": course_fit,
            "confidence": FIT_CONFIDENCE,
            "interpretation": (
                f"Expected to {'beat' if predicted_sg >= 0 else 'trail'} the field by "
                f"{abs(predicted_sg):.2f} strokes per round; the course suits them "
                f"{'better' if course_fit >= 0 else 'worse'} than their average by {abs(course_fit):.2f}"
            ),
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
