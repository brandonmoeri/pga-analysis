"""
Rankings router - tournament and player rankings.
"""

from fastapi import APIRouter, HTTPException
from typing import List, Optional
import logging

from backend.app.models import ErrorResponse, PlayerRanking, RankingRequest, RankingResponse
from backend.app.services.data import DataService, DataUnavailableError
from backend.app.services.ranking import RankingService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/rankings", tags=["rankings"])

UNAVAILABLE = {503: {"model": ErrorResponse, "description": "Data is temporarily unavailable"}}


@router.post(
    "/tournament",
    response_model=RankingResponse,
    summary="Get tournament rankings",
    description="Rank players at a tournament's first course, and across all of its courses, by "
                "predicted strokes gained (expected to play well here) or course fit (suits the "
                "course more than their usual level), as `sort_by` says",
    responses=UNAVAILABLE,
)
async def get_tournament_rankings(request: RankingRequest):
    """Generate tournament rankings."""
    try:
        for course_id in request.courses:
            if not DataService.course_exists(course_id):
                raise HTTPException(status_code=404, detail=f"Course '{course_id}' not found")

        first = request.courses[0] if request.courses else None
        per_course = (
            RankingService.rank_players_for_course(first, top_n=request.top_n, sort_by=request.sort_by)
            if first else None
        )
        ranking = RankingService.aggregate_tournament_ranking(
            tournament_name=request.tournament_name,
            courses=request.courses,
            top_n=request.top_n,
            sort_by=request.sort_by,
        )

        return RankingResponse(
            tournament_name=request.tournament_name,
            course_id=first or "unknown",
            sort_by=request.sort_by,
            rankings=[PlayerRanking(**item) for item in (per_course["rankings"] if per_course else [])],
            aggregate_ranking=[
                PlayerRanking(**item) for item in ranking["aggregate_ranking"]
            ],
        )
    except HTTPException:
        raise
    except DataUnavailableError as e:
        logger.exception(f"Cannot rank: {e}")
        raise HTTPException(status_code=503, detail="Data is temporarily unavailable")
    except Exception as e:
        logger.exception(f"Error in get_tournament_rankings: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get(
    "/player/{player_id}/course-fits",
    summary="Get player course fit profile",
    description="A player's predicted strokes gained and course fit at every course, best fit first, "
                "with their rank in each course's field by each",
    responses=UNAVAILABLE,
)
async def get_player_course_fits(player_id: str):
    """Get player's course fit profile."""
    try:
        scores = DataService.get_player_scores(player_id)
        if scores.empty:
            raise HTTPException(status_code=404, detail=f"Player '{player_id}' not found")
        fits = [
            {
                "course_id": row.course_id,
                "predicted_sg": float(row.predicted_sg),
                "course_fit": float(row.course_fit),
                "predicted_rank": int(row.predicted_rank),
                "course_fit_rank": int(row.course_fit_rank),
            }
            for row in scores.itertuples(index=False)
        ]
        return {
            "player_id": player_id,
            "player_name": scores["player_name"].iloc[0],
            "course_fits": fits,
            # Course fit averages to zero by definition, so only predicted SG has a useful mean.
            "average_predicted_sg": float(scores["predicted_sg"].mean()),
            "courses_analyzed": len(fits),
        }
    except HTTPException:
        raise
    except DataUnavailableError as e:
        logger.exception(f"Cannot read course fits: {e}")
        raise HTTPException(status_code=503, detail="Data is temporarily unavailable")
    except Exception as e:
        logger.exception(f"Error getting player course fits: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get(
    "/course/{course_id}/difficulty",
    summary="Get course selectivity metrics",
    description="The mean and spread of course fit and predicted strokes gained across a course's "
                "scored field. A larger course_fit_std means the course separates players more by "
                "fit; selectivity_rank ranks that spread against every scored course (1 = largest)",
    responses=UNAVAILABLE,
)
async def get_course_difficulty(course_id: str):
    """A course's fit spread, from the precomputed field scores."""
    try:
        if not DataService.course_exists(course_id):
            raise HTTPException(status_code=404, detail=f"Course '{course_id}' not found")
        summary = DataService.get_course_fit_summary(course_id)
        if summary is None:
            raise HTTPException(status_code=404, detail=f"No scores for course '{course_id}'")
        return summary
    except HTTPException:
        raise
    except DataUnavailableError as e:
        logger.exception(f"Cannot read course scores: {e}")
        raise HTTPException(status_code=503, detail="Data is temporarily unavailable")
    except Exception as e:
        logger.exception(f"Error getting course difficulty: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")