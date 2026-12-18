"""
Model explanations: SHAP contributions for the course fit model.

Uses XGBoost's built-in TreeSHAP (``pred_contribs``) on the feature row stored
in field_scores.csv, so it needs no extra dependency and runs on one row.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import xgboost as xgb

from backend.app.services.course_fit import CourseFitService
from backend.app.services.data import DataService
from backend.app.utils.model_loader import ModelCache

logger = logging.getLogger(__name__)


class ExplanationService:
    """Handle model explanations."""

    @classmethod
    def get_local_explanation(cls, player_id: str, course_id: str, top_n: int = 10) -> Optional[Dict]:
        """
        SHAP contributions to a player's course fit score, largest magnitude first.

        Returns None if the model isn't loaded or the player isn't scored at the
        course. Raises DataUnavailableError if the scores aren't built.
        """
        model = ModelCache.get_model("course_fit")
        names = ModelCache.get_feature_names("course_fit")
        if model is None or names is None:
            return None
        row = DataService.get_score(player_id, course_id)
        if row is None:
            return None

        X = pd.DataFrame([{f: row.get(f) for f in names}], columns=names, dtype=float)
        # The last column is the bias term: the model's average prediction.
        contribs = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0]
        shap, base = contribs[:-1], float(contribs[-1])
        order = np.argsort(np.abs(shap))[::-1][:top_n]

        return {
            "player_id": str(player_id),
            "course_id": course_id,
            "base_value": base,
            "prediction": float(shap.sum() + base),
            "top_features": [
                {
                    "feature": names[i],
                    "shap_value": float(shap[i]),
                    "feature_value": None if pd.isna(X.iat[0, i]) else float(X.iat[0, i]),
                }
                for i in order
            ],
        }

    @classmethod
    def get_global_feature_importance(cls, top_n: int = 15) -> Optional[List[Dict]]:
        """The course fit model's feature importances (gain)."""
        return CourseFitService.get_feature_importance(top_n=top_n)
