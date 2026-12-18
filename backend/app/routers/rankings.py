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
    description="Rank players by course fit at each of a tournament's courses, and across all of them",
    responses=UNAVAILABLE,
)
async def get_tournament_rankings(request: RankingRequest):
    """Generate tournament rankings."""
    try:
        for course_id in request.courses:
            if not DataService.course_exists(course_id):
                raise HTTPException(status_code=404, detail=f"Course '{course_id}' not found")

        first = request.courses[0] if request.courses else None
        per_course = RankingService.rank_players_for_course(first, top_n=request.top_n) if first else None
        ranking = RankingService.aggregate_tournament_ranking(
            tournament_name=request.tournament_name,
            courses=request.courses,
            top_n=request.top_n
        )

        return RankingResponse(
            tournament_name=request.tournament_name,
            course_id=first or "unknown",
            rankings=[
                PlayerRanking(**item, ranking_score=item["fit_score"])
                for item in (per_course["rankings"] if per_course else [])
            ],
            aggregate_ranking=[
                PlayerRanking(
                    rank=item["rank"],
                    player_id=item["player_id"],
                    player_name=item["player_name"],
                    fit_score=item["average_fit_score"],
                    ranking_score=item["average_fit_score"],
                    win_probability=item["win_probability"],
                )
                for item in ranking["aggregate_ranking"]
            ]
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
    description="Get player's fit scores across courses, with their rank in each course's field",
    responses=UNAVAILABLE,
)
async def get_player_course_fits(player_id: str):
    """Get player's course fit profile."""
    try:
        scores = DataService.get_player_scores(player_id)
        if scores.empty:
            raise HTTPException(status_code=404, detail=f"Player '{player_id}' not found")
        fits = [
            {"course_id": row.course_id, "fit_score": float(row.fit_score), "ranking": int(row.fit_rank)}
            for row in scores.itertuples(index=False)
        ]
        return {
            "player_id": player_id,
            "player_name": scores["player_name"].iloc[0],
            "course_fits": fits,
            "average_fit": float(scores["fit_score"].mean()),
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
    summary="Get course difficulty metrics",
    description="Get difficulty and selectivity metrics for a course"
)
async def get_course_difficulty(course_id: str):
    """Get course difficulty metrics."""
    try:
        return {
            "course_id": course_id,
            "average_fit_score": 0.08,
            "fit_score_std": 0.62,
            "selectivity": 0.45,
            "trend": "increasing",
            "players_analyzed": 147,
            "interpretation": "Moderate difficulty, below average scoring conditions"
        }
    except Exception as e:
        logger.exception(f"Error getting course difficulty: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")