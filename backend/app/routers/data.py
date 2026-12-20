"""
Data router - players, courses and data metadata.
"""

from fastapi import APIRouter, HTTPException
import logging

from backend.app.models import ErrorResponse
from backend.app.services.data import DataService, DataUnavailableError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/data", tags=["data"])

INTERNAL_SERVER_ERROR = "Internal server error"

INTERNAL_ERROR_RESPONSES = {
    500: {"model": ErrorResponse, "description": INTERNAL_SERVER_ERROR},
}


@router.get(
    "/stats/player/{player_id}",
    summary="Get player statistics",
    description="Get a player's recent form (strokes gained over their last 10 events)",
    responses={
        **INTERNAL_ERROR_RESPONSES,
        404: {"model": ErrorResponse, "description": "Player not found"},
        503: {"model": ErrorResponse, "description": "Data is temporarily unavailable"},
    },
)
async def get_player_stats(player_id: str):
    """A player's recent form, from the players table the training pipeline writes."""
    try:
        player = DataService.get_player(player_id)
        if player is None:
            raise HTTPException(status_code=404, detail=f"Player '{player_id}' not found")
        return {
            "player_id": player["player_id"],
            "name": player["player_name"],
            "statistics": {k: v for k, v in player.items() if k not in ("player_id", "player_name")},
            "last_updated": DataService.last_modified("players.csv"),
        }
    except HTTPException:
        raise
    except DataUnavailableError as e:
        logger.exception(f"Cannot read player stats: {e}")
        raise HTTPException(status_code=503, detail="Data is temporarily unavailable")
    except Exception as e:
        logger.exception(f"Error getting player stats: {e}")
        raise HTTPException(status_code=500, detail=INTERNAL_SERVER_ERROR)


@router.get(
    "/players",
    summary="List available players",
    description="Get the players that predictions can be requested for, as {id, name}",
    responses=INTERNAL_ERROR_RESPONSES,
)
async def get_players():
    """Get list of available players."""
    try:
        players = DataService.get_players_list()
        return {
            "total_players": len(players),
            "players": players,
        }
    except Exception as e:
        logger.exception(f"Error getting players: {e}")
        raise HTTPException(status_code=500, detail=INTERNAL_SERVER_ERROR)


@router.get(
    "/courses",
    summary="List available courses",
    description="Get list of courses in database with features",
    responses=INTERNAL_ERROR_RESPONSES,
)
async def get_courses():
    """Get list of available courses."""
    try:
        courses = DataService.get_courses_list()
        return {
            "total_courses": len(courses),
            "courses": courses,
        }
    except Exception as e:
        logger.exception(f"Error getting courses: {e}")
        raise HTTPException(status_code=500, detail=INTERNAL_SERVER_ERROR)


@router.get(
    "/info",
    summary="Get data information",
    description="Player and course counts, and when `python -m pipeline.train` last wrote the field scores",
    responses=INTERNAL_ERROR_RESPONSES,
)
async def get_data_info():
    """Get information about available data."""
    try:
        return {
            "players": DataService.get_player_stats_dict()["count"],
            "courses": DataService.get_course_features_dict()["count"],
            "last_updated": DataService.last_modified("field_scores.csv"),
        }
    except Exception as e:
        logger.exception(f"Error getting data info: {e}")
        raise HTTPException(status_code=500, detail=INTERNAL_SERVER_ERROR)