"""
Predictions router - player outcome predictions.
"""

from fastapi import APIRouter, HTTPException
from typing import Optional
from datetime import datetime
import logging

from backend.app.models import (
    PredictionRequest,
    PredictionResponse,
    OutcomeProbabilities,
    CourseHistory,
    ErrorResponse,
)
from backend.app.services.outcomes import OutcomeService
from backend.app.services.course_fit import CourseFitService
from backend.app.services.data import DataService, DataUnavailableError
from backend.app.services.explanations import ExplanationService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/predictions", tags=["predictions"])

@router.post(
    "/player-outcome",
    response_model=PredictionResponse,
    summary="Predict player tournament outcomes",
    description="Predict make cut, top-10, and win probabilities for a player at a course",
    responses={
        404: {"model": ErrorResponse, "description": "Player or course not found"},
        500: {"model": ErrorResponse, "description": "Prediction could not be generated"},
        503: {"model": ErrorResponse, "description": "Data is temporarily unavailable"},
    },
)
async def predict_player_outcome(request: PredictionRequest):
    """Predict tournament outcomes for a player at a specific course."""
    try:
        if not DataService.player_exists(request.player_id):
            raise HTTPException(status_code=404, detail=f"Player '{request.player_id}' not found")
        if not DataService.course_exists(request.course_id):
            raise HTTPException(status_code=404, detail=f"Course '{request.course_id}' not found")

        fit_result = CourseFitService.predict_player_course_fit(request.player_id, request.course_id)
        outcome_result = OutcomeService.predict_player_outcomes(request.player_id, request.course_id)
        if not outcome_result:
            # Both IDs exist, but the player has no scores at this course.
            raise HTTPException(
                status_code=404,
                detail=f"No prediction for player '{request.player_id}' at course '{request.course_id}'",
            )

        row = DataService.get_score(request.player_id, request.course_id) or {}
        course_history = None
        if row.get("course_appearances") and row.get("course_avg_sg") is not None:
            course_history = CourseHistory(
                sg_avg=row["course_avg_sg"],
                appearances=int(row["course_appearances"]),
            )

        explanation = ExplanationService.get_local_explanation(request.player_id, request.course_id, top_n=5)
        top_features = [
            {"feature": f["feature"], "importance": abs(f["shap_value"]), "value": f["feature_value"]}
            for f in (explanation or {}).get("top_features", [])
        ]

        return PredictionResponse(
            player_id=request.player_id,
            player_name=row.get("player_name"),
            course_id=request.course_id,
            predicted_sg=fit_result["predicted_sg"] if fit_result else None,
            course_fit=fit_result["course_fit"] if fit_result else None,
            outcome_probabilities=OutcomeProbabilities(
                make_cut=outcome_result["make_cut_probability"],
                top_10=outcome_result["top_10_probability"],
                win=outcome_result["win_probability"]
            ),
            in_field=outcome_result.get("in_field"),
            confidence=outcome_result["overall_confidence"],
            top_features=top_features,
            course_history=course_history,
            timestamp=datetime.now()
        )
    except HTTPException:
        raise
    except DataUnavailableError as e:
        logger.exception(f"Cannot validate prediction request: {e}")
        raise HTTPException(status_code=503, detail="Data is temporarily unavailable")
    except Exception as e:
        logger.exception(f"Error in predict_player_outcome: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")
    
@router.get(
    "/historical/{player_id}",
    summary="Get player prediction history",
    description="Retrieve historical predictions for a player",
    responses={
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)
async def get_prediction_history(player_id: str, limit: int = 10):
    """Get historical predictions for a player."""
    try:
        return {
            "player_id": player_id,
            "prediction_count": 0,
            "predictions": [],
            "note": "Prediction history not yet implemented - requires database"
        }
    except Exception as e:
        logger.exception(f"Error getting prediction history: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")