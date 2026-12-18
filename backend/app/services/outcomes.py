"""
Outcome predictions (make cut, top-10, win), read from the scores
`python -m pipeline.train` precomputes by simulating each course's event.
"""

import json
import logging
from typing import Dict, Optional

from backend.app.config import settings
from backend.app.services.data import DataService

logger = logging.getLogger(__name__)

# Placeholder: the API reports a confidence, but none is defined for these models yet.
OUTCOME_CONFIDENCE = 0.65

# model_metrics.json model name -> API name
METRIC_NAMES = {"sim_made_cut": "make_cut", "sim_top_10": "top_10", "sim_win": "win"}


def _in_field(value) -> Optional[bool]:
    """The table's in_field flag, or None for tables built before it existed."""
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


class OutcomeService:
    """Handle outcome predictions."""

    @classmethod
    def predict_player_outcomes(cls, player_id: str, course_id: str) -> Optional[Dict]:
        """
        Make cut, top-10 and win probabilities for a player at a course, or None if
        the player isn't scored there. Raises DataUnavailableError if the scores
        aren't built.
        """
        row = DataService.get_score(player_id, course_id)
        if row is None:
            return None
        return {
            "player_id": str(player_id),
            "course_id": course_id,
            "make_cut_probability": float(row["make_cut_prob"]),
            "top_10_probability": float(row["top_10_prob"]),
            "win_probability": float(row["win_prob"]),
            "in_field": _in_field(row.get("in_field")),
            "overall_confidence": OUTCOME_CONFIDENCE,
        }

    @classmethod
    def get_calibration_info(cls) -> Optional[Dict]:
        """Held-out scores from the last training run, or None if it skipped evaluation."""
        path = settings.data_path / "processed" / "model_metrics.json"
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as e:
            logger.error(f"Error reading {path}: {e}")
            return None

        models = {}
        for m in raw.get("models", []):
            name = METRIC_NAMES.get(m.get("model"))
            if name:
                models[name] = {
                    "brier_score": m.get("score"),
                    "baseline_brier_score": m.get("baseline"),
                    "roc_auc": m.get("ROC AUC"),
                    "test_rows": m.get("test rows"),
                }
        return {"models": models, "note": f"Scored on the held-out {raw.get('test_season', 'test')} season"}
