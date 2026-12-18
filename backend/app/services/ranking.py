"""
Tournament rankings, from the course fit scores `python -m pipeline.train` precomputes.
"""

import logging
from typing import Dict, List, Optional

import pandas as pd

from backend.app.services.data import DataService

logger = logging.getLogger(__name__)


class RankingService:
    """Handle tournament rankings."""

    @classmethod
    def rank_players_for_course(
        cls,
        course_id: str,
        player_ids: Optional[List[str]] = None,
        top_n: int = 50,
    ) -> Dict:
        """
        Rank players at a course by fit score, best first.

        Args:
            course_id: Course identifier
            player_ids: Players to rank (default: everyone scored at the course)
            top_n: Number of players to return

        Raises DataUnavailableError if the scores aren't built.
        """
        field = DataService.get_course_field(course_id)
        if player_ids is not None:
            field = field[field["player_id"].isin([str(p) for p in player_ids])]

        rankings = [
            {
                "rank": rank,
                "player_id": row.player_id,
                "player_name": row.player_name,
                "fit_score": float(row.fit_score),
                "win_probability": float(row.win_prob),
            }
            for rank, row in enumerate(field.head(top_n).itertuples(index=False), 1)
        ]
        return {
            "course_id": course_id,
            "total_ranked": len(rankings),
            "rankings": rankings,
            "method": "course_fit_model",
        }

    @classmethod
    def aggregate_tournament_ranking(cls, tournament_name: str, courses: List[str], top_n: int = 50) -> Dict:
        """
        Rank players by their mean fit score across a tournament's courses.

        Every scored player counts, not only each course's top ``top_n``, so a
        player who just misses the cut-off at one course isn't dropped.
        Raises DataUnavailableError if the scores aren't built.
        """
        fields = [DataService.get_course_field(c) for c in courses]
        fields = [f for f in fields if len(f)]
        if not fields:
            return {"tournament": tournament_name, "courses_analyzed": 0, "aggregate_ranking": [],
                    "aggregation_method": "mean_fit_score"}

        combined = (
            pd.concat(fields)
            .groupby(["player_id", "player_name"], as_index=False)
            .agg(average_fit_score=("fit_score", "mean"), win_probability=("win_prob", "mean"),
                 courses_analyzed=("course_id", "nunique"))
            .sort_values(["average_fit_score", "player_id"], ascending=[False, True])
            .head(top_n)
        )
        aggregate = [
            {
                "rank": rank,
                "player_id": row.player_id,
                "player_name": row.player_name,
                "average_fit_score": float(row.average_fit_score),
                "win_probability": float(row.win_probability),
                "courses_analyzed": int(row.courses_analyzed),
            }
            for rank, row in enumerate(combined.itertuples(index=False), 1)
        ]
        return {
            "tournament": tournament_name,
            "courses_analyzed": len(fields),
            "aggregate_ranking": aggregate,
            "aggregation_method": "mean_fit_score",
        }
