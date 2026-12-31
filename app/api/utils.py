#!/usr/bin/env python3
"""
API Utilities
Shared functions and utilities for the NFL API
"""

import os
import pandas as pd
import numpy as np
import logging
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)


def _to_pandas(df):
    """Convert a Polars DataFrame to Pandas, or return as-is if already Pandas.

    nflreadpy returns Polars DataFrames; test fixtures supply Pandas DataFrames
    directly.  This helper lets both paths work without changing either.
    """
    return df.to_pandas() if hasattr(df, "to_pandas") else df


def record_summary(wins: int, losses: int, ties: int = 0) -> dict:
    """A win-loss record the way standings print it: 5-9-1, a tie as half a win."""
    games = wins + losses + ties
    return {
        "wins": wins, "losses": losses, "ties": ties,
        "record": f"{wins}-{losses}" + (f"-{ties}" if ties else ""),
        "win_percentage": round((wins + ties / 2) / games * 100, 1) if games else 0,
    }


def get_current_nfl_season() -> int:
    """Return the year of the current or most recently completed NFL season.

    The NFL season is named for the year it starts (September).
    January–August refer to the previous year's season (playoffs / off-season).

    Examples
    --------
    Called on 2026-02-23  → 2025  (2025 season playoffs/Super Bowl window)
    Called on 2026-09-10  → 2026  (2026 season has just kicked off)
    Called on 2027-03-01  → 2026  (2026 season is complete, off-season)
    """
    now = datetime.now()
    return now.year if now.month >= 9 else now.year - 1


def clean_data_for_json(data):
    """Clean data to make it JSON serializable - simplified reliable version"""
    try:
        if isinstance(data, dict):
            return {k: clean_data_for_json(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [clean_data_for_json(item) for item in data]
        elif isinstance(data, pd.DataFrame):
            logger.debug(f"Processing DataFrame with shape: {data.shape}")
            
            # Use the reliable approach - convert to records first, then clean
            try:
                raw_records = data.to_dict('records')
                cleaned_records = []
                
                for record in raw_records:
                    cleaned_record = {}
                    for key, value in record.items():
                        # Handle different types of problematic values
                        if pd.isna(value):
                            cleaned_record[key] = None
                        elif isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
                            cleaned_record[key] = None
                        elif isinstance(value, (np.integer, np.floating)):
                            # Convert numpy types to Python types
                            if np.isnan(value) or np.isinf(value):
                                cleaned_record[key] = None
                            else:
                                cleaned_record[key] = value.item()
                        elif isinstance(value, np.ndarray):
                            cleaned_record[key] = value.tolist()
                        else:
                            cleaned_record[key] = value
                    cleaned_records.append(cleaned_record)
                
                logger.debug(f"✅ DataFrame cleaned successfully: {len(cleaned_records)} records")
                return cleaned_records
                
            except Exception as df_error:
                logger.error(f"Error processing DataFrame: {df_error}")
                # Final fallback - return empty list rather than crash
                logger.warning("Returning empty list as fallback")
                return []
                
        elif isinstance(data, pd.Series):
            try:
                # Convert series to list, handling NaN values
                result = []
                for value in data:
                    if pd.isna(value) or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
                        result.append(None)
                    elif isinstance(value, (np.integer, np.floating)):
                        result.append(value.item())
                    else:
                        result.append(value)
                return result
            except Exception:
                return data.tolist()
                
        elif isinstance(data, (np.integer, np.floating)):
            if np.isnan(data) or np.isinf(data):
                return None
            return data.item()
        elif isinstance(data, np.ndarray):
            return data.tolist()
        elif pd.isna(data) or (isinstance(data, float) and (np.isnan(data) or np.isinf(data))):
            return None
        else:
            return data
            
    except Exception as e:
        logger.error(f"Unexpected error in clean_data_for_json: {e}")
        logger.error(f"Data type: {type(data)}")
        import traceback
        logger.error(f"Full traceback: {traceback.format_exc()}")
        # Return a safe fallback rather than crashing
        if isinstance(data, pd.DataFrame):
            return []
        elif isinstance(data, (list, dict)):
            return data
        else:
            return None

def _orm_to_dict(obj) -> dict:
    """Convert a SQLAlchemy ORM row to a plain Python dict.

    Strips SA internal state keys (those starting with '_').
    """
    return {k: v for k, v in obj.__dict__.items() if not k.startswith("_")}


#: Which version of the scoring rule a stored score was computed under. The
#: lineup and accuracy records carry it, and the daily scoring jobs re-score
#: anything stamped with an older one -- actuals only, never a frozen
#: projection. Change it whenever `fanduel_points` changes what it pays.
#:   (none)                 -2 per fumble whether lost or not; 2pt paid 0
#:   fanduel-2026-11-12     FanDuel's rule: -2 per fumble LOST, +2 per 2pt
#:   fanduel-2026-11-13     ...and +6 per return TD or offensive fumble-recovery TD
#:   fanduel-2026-11-13b    same points; slate names now matched by
#:                          nfl_projections.names (a missed FanDuel spelling
#:                          had scored as a played zero in the lineup
#:                          baselines), so every build re-scores once
SCORING_RULE = "fanduel-2026-11-13b"


def fanduel_points(row) -> float:
    """FanDuel fantasy points for one player-game from its component stats.

    ``row`` is anything with a ``.get`` (dict, pandas Series). Mirrors
    ``nfl_projections.scoring.fanduel_points_from_stats``, which is what the
    training target is scored on -- kept here so DB-only code paths can score
    without importing that package, which drags in TensorFlow. Anything
    compared against a projection must use THIS function: score the actual on a
    different scale and the difference shows up as model error.

    FanDuel charges -2 for a fumble LOST and pays +2 for a two-point
    conversion. Until 2026-11-12 this charged every fumble and paid nothing
    for a conversion; 166 of 2,872 scored 2026 player-weeks moved, mostly by 2.
    The lost-fumble columns are read and nothing else: falling back to the
    all-fumbles columns when they are missing would quietly restore the old
    rule.

    It also pays +6 for a return touchdown (``special_teams_tds``) and for an
    offensive fumble recovery touchdown (``fumble_recovery_tds``); nflverse
    never puts one play in both. Neither was counted before 2026-11-13.

    Accepts either ``interceptions`` (the API stats schema) or
    ``passing_interceptions`` (the nflverse/projection name). Note
    api.player_grades has its own fumble-free variant, deliberately left alone
    so published grades don't move.
    """
    def v(*names):
        for name in names:
            val = row.get(name)
            if val is not None and val == val:  # not None, not NaN
                return float(val)
        return 0.0

    py, ry, recy = v("passing_yards"), v("rushing_yards"), v("receiving_yards")
    fumbles_lost = (v("rushing_fumbles_lost") + v("receiving_fumbles_lost")
                    + v("sack_fumbles_lost"))
    two_point = (v("passing_2pt_conversions") + v("rushing_2pt_conversions")
                 + v("receiving_2pt_conversions"))
    return (
        py * 0.04 + v("passing_tds") * 4 + v("interceptions", "passing_interceptions") * -1
        + (3 if py >= 300 else 0)
        + ry * 0.1 + v("rushing_tds") * 6 + (3 if ry >= 100 else 0)
        + v("receptions") * 0.5 + recy * 0.1 + v("receiving_tds") * 6
        + (3 if recy >= 100 else 0)
        + fumbles_lost * -2
        + two_point * 2
        + (v("special_teams_tds") + v("fumble_recovery_tds")) * 6
    )


def _normalize_stats_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map nflreadpy load_player_stats column names to the API schema."""
    return df.rename(columns={
        "team": "recent_team",
        "passing_interceptions": "interceptions",
    })


# ---------------------------------------------------------------------------
# DB-first DataFrame loaders
#
# These return pandas DataFrames from the database when a season has been
# loaded, and fall back to nflreadpy otherwise. They back the NickKnows-parity
# endpoints (stat leaders, FPA, opportunities, team results) which port Celery
# pipelines that operated on DataFrames, so a DataFrame is the natural currency.
# ---------------------------------------------------------------------------

def load_weekly_stats_df(db, season: int) -> pd.DataFrame:
    """Weekly player stats for a season as a DataFrame (DB-first)."""
    try:
        from database.models import PlayerStat
        rows = db.query(PlayerStat).filter(PlayerStat.season == season).all()
        if rows:
            return pd.DataFrame([_orm_to_dict(r) for r in rows])
    except Exception as e:
        logger.warning("DB weekly stats unavailable, falling back to nflreadpy: %s", e)
    import nflreadpy as nfl
    return _normalize_stats_columns(_to_pandas(nfl.load_player_stats(seasons=[season])))


def load_schedules_df(db, season: int) -> pd.DataFrame:
    """Schedules for a season as a DataFrame (DB-first)."""
    try:
        from database.models import Schedule
        rows = db.query(Schedule).filter(Schedule.season == season).all()
        if rows:
            return pd.DataFrame([_orm_to_dict(r) for r in rows])
    except Exception as e:
        logger.warning("DB schedules unavailable, falling back to nflreadpy: %s", e)
    import nflreadpy as nfl
    return _to_pandas(nfl.load_schedules(seasons=[season]))


def load_weekly_rosters_df(db, season: int) -> pd.DataFrame:
    """Weekly rosters for a season as a DataFrame (DB-first)."""
    try:
        from database.models import PlayerRoster
        rows = db.query(PlayerRoster).filter(PlayerRoster.season == season).all()
        if rows:
            return pd.DataFrame([_orm_to_dict(r) for r in rows])
    except Exception as e:
        logger.warning("DB rosters unavailable, falling back to nflreadpy: %s", e)
    from nflverse_compat import load_rosters_weekly
    df = _to_pandas(load_rosters_weekly(season))
    return df.rename(columns={"gsis_id": "player_id", "full_name": "player_name"})


# Columns needed to compute opportunities from play-by-play.
_PBP_OPP_COLUMNS = [
    "play_type", "down", "yardline_100", "air_yards",
    "receiver_player_id", "rusher_player_id", "posteam", "week",
]
# Read when the table has them, which production's does: a quarterback's pass
# attempts are his opportunities. An older or hand-built table without them
# still serves everything else rather than falling through to a network fetch.
_PBP_OPP_OPTIONAL = ["passer_player_id", "sack"]


def load_pbp_df(db, season: int, week: Optional[int] = None) -> pd.DataFrame:
    """Regular-season play-by-play columns needed for opportunity metrics.

    DB-first via raw SQL against the play_by_play table; falls back to
    nflreadpy. Always restricted to season_type == 'REG'.
    """
    from sqlalchemy import text
    try:
        conditions = ["season = :season", "season_type = 'REG'"]
        params: dict = {"season": season}
        if week is not None:
            conditions.append("week = :week")
            params["week"] = week
        where = " AND ".join(conditions)
        for columns in (_PBP_OPP_COLUMNS + _PBP_OPP_OPTIONAL, _PBP_OPP_COLUMNS):
            sql = f"SELECT {', '.join(columns)} FROM play_by_play WHERE {where}"
            try:
                rows = db.execute(text(sql), params).mappings().all()
            except Exception as e:
                db.rollback()
                if columns is _PBP_OPP_COLUMNS:
                    raise
                logger.info("play_by_play lacks %s (%s); reading without them",
                            _PBP_OPP_OPTIONAL, e)
                continue
            if rows:
                return pd.DataFrame([dict(r) for r in rows])
            break
    except Exception as e:
        logger.warning("DB PBP unavailable, falling back to nflreadpy: %s", e)
    import nflreadpy as nfl
    df = _to_pandas(nfl.load_pbp(seasons=[season]))
    if "season_type" in df.columns:
        df = df[df["season_type"] == "REG"]
    if week is not None:
        df = df[df["week"] == week]
    keep = [c for c in _PBP_OPP_COLUMNS + _PBP_OPP_OPTIONAL if c in df.columns]
    return df[keep].copy()


def check_grading_systems():
    """Check availability of grading systems"""
    systems = {
        "player_grading": False,
        "coaching_analytics": False
    }
    
    try:
        from functions.players.grading import EnhancedNFLPlayerGrader
        systems["player_grading"] = True
        logger.info("✅ Player grading system available")
    except Exception as e:
        logger.warning(f"⚠️ Player grading system not available: {e}")
    
    try:
        from functions.coaching.grading import RosterAwareCoachingAnalytics
        systems["coaching_analytics"] = True
        logger.info("✅ Coaching analytics system available")
    except Exception as e:
        logger.warning(f"⚠️ Coaching analytics system not available: {e}")
    
    return systems

def get_player_grader(years):
    """Get player grader instance"""
    try:
        from functions.players.grading import EnhancedNFLPlayerGrader
        return EnhancedNFLPlayerGrader(years=years)
    except Exception as e:
        logger.error(f"Failed to initialize player grader: {e}")
        raise

def get_sportradar_coaches_client():
    """Return a SportradarCoachesClient if SPORTRADAR_API_KEY is set, else None."""
    api_key = os.getenv("SPORTRADAR_API_KEY")
    if not api_key:
        return None
    try:
        from functions.data.sportradar_coaches import SportradarCoachesClient
        access_level = os.getenv("SPORTRADAR_ACCESS_LEVEL", "trial")
        return SportradarCoachesClient(api_key, access_level)
    except Exception as e:
        logger.error(f"Failed to initialise SportradarCoachesClient: {e}")
        return None


def get_coaching_analytics(years):
    """Get coaching analytics instance"""
    try:
        from functions.coaching.grading import RosterAwareCoachingAnalytics
        analytics = RosterAwareCoachingAnalytics(years=years)
        analytics.load_data()
        analytics.extract_coaching_info()
        return analytics
    except Exception as e:
        logger.error(f"Failed to initialize coaching analytics: {e}")
        raise