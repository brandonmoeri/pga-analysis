"""
Explanations router - SHAP model interpretability
"""

from fastapi import APIRouter, HTTPException
from typing import List
from datetime import datetime
import logging

from backend.app.models import ErrorResponse, ExplanationRequest, ExplanationResponse, LocalExplanation, FeatureImportance
from backend.app.services.data import DataService, DataUnavailableError
from backend.app.services.explanations import ExplanationService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/explanations", tags=["explanations"])

@router.post(
    "/local",
    response_model=ExplanationResponse,
    summary="Get SHAP explanation for prediction",
    description="Get local SHAP explanation showing feature contributions for a specific prediction",
    responses={
        404: {"model": ErrorResponse, "description": "Player or course not found"},
        503: {"model": ErrorResponse, "description": "Data or model is temporarily unavailable"},
    },
)
async def get_local_explanation(request: ExplanationRequest):
    """Get SHAP explanation for a player-course prediction."""
    try:
        if not DataService.player_exists(request.player_id):
            raise HTTPException(status_code=404, detail=f"Player '{request.player_id}' not found")
        if not DataService.course_exists(request.course_id):
            raise HTTPException(status_code=404, detail=f"Course '{request.course_id}' not found")
        if DataService.get_score(request.player_id, request.course_id) is None:
            raise HTTPException(
                status_code=404,
                detail=f"No prediction for player '{request.player_id}' at course '{request.course_id}'",
            )

        explanation = ExplanationService.get_local_explanation(
            player_id=request.player_id,
            course_id=request.course_id,
            top_n=request.top_n
        )

        if not explanation:
            # The row exists, so the course fit model isn't loaded.
            raise HTTPException(status_code=503, detail="Course fit model is not loaded")
        
        top_features = [
            FeatureImportance(
                feature=f["feature"],
                importance=abs(f["shap_value"]),
                shap_value=f["shap_value"],
                contribution="positive" if f["shap_value"] >= 0 else "negative"
            )
            for f in explanation["top_features"]
        ]

        global_features = ExplanationService.get_global_feature_importance(top_n=request.top_n) or []
        global_feature_importance = [
            FeatureImportance(feature=f["feature"], importance=f["importance"])
            for f in global_features
        ]

        return ExplanationResponse(
            player_id=request.player_id,
            course_id=request.course_id,
            local_explanation=LocalExplanation(
                player_id=request.player_id,
                course_id=request.course_id,
                prediction=explanation["prediction"],
                top_features=top_features,
                base_value=explanation["base_value"]
            ),
            global_feature_importance=global_feature_importance,
            timestamp=datetime.now()
        )
    except HTTPException:
        raise
    except DataUnavailableError as e:
        logger.exception(f"Cannot explain prediction: {e}")
        raise HTTPException(status_code=503, detail="Data is temporarily unavailable")
    except Exception as e:
        logger.exception(f"Error in get_local_explanations: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")
    
@router.get(
    "/feature-importance",
    response_model=List[FeatureImportance],
    summary="Get global feature importance",
    description="Get top contributing features across all predictions"
)
async def get_feature_importance(top_n: int = 15):
    """Get global feature importance."""
    try:
        features = ExplanationService.get_global_feature_importance(top_n=top_n)

        if features is None:
            return []
        
        return [
            FeatureImportance(
                feature=f["feature"],
                importance=f["importance"],
                contribution="positive"
            )
            for f in features
        ]
    except Exception as e:
        logger.exception(f"Error getting feature importance: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")