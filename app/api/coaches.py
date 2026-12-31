#!/usr/bin/env python3
"""
Coaches API Router
Handles all coach-related endpoints including grading.

Records come from the schedules table, play-calling from play_by_play.
"""

from fastapi import APIRouter, HTTPException, Query, Depends
from datetime import datetime, timedelta
from typing import List, Optional
import logging
from sqlalchemy import func, or_, text
from sqlalchemy.orm import Session

from .utils import (
    clean_data_for_json,
    get_sportradar_coaches_client,
    record_summary,
)
from database.session import get_db
from database.models import AnalyticsJobStatus, CoachSeasonAnalytics, Schedule

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

def _build_coaching_records(schedules):
    """
    Build coach records from a list of Schedule ORM rows.

    Returns: {coach_name: {season: {"wins", "losses", "ties", "playoff_wins",
    "playoff_losses", "teams"}}}. Wins, losses and ties are the regular season's.
    Only counts completed games (both scores present).
    """
    records: dict = {}
    for g in schedules:
        if g.home_score is None or g.away_score is None:
            continue
        home_win = g.home_score > g.away_score
        tie = g.home_score == g.away_score
        for coach, team, won in [
            (g.home_coach, g.home_team, home_win),
            (g.away_coach, g.away_team, not home_win),
        ]:
            if not coach:
                continue
            season_map = records.setdefault(coach, {})
            entry = season_map.setdefault(g.season, {
                "wins": 0, "losses": 0, "ties": 0,
                "playoff_wins": 0, "playoff_losses": 0, "teams": set()})
            entry["teams"].add(team)
            outcome = "ties" if tie else "wins" if won else "losses"
            if g.game_type not in (None, "REG"):
                outcome = f"playoff_{outcome}"
            entry[outcome] += 1
    return records


def _format_seasons(season_records: dict) -> list:
    """Convert _build_coaching_records' seasons → sorted list of season dicts."""
    return [{
        "season": season,
        "teams": sorted(data["teams"]),
        **record_summary(data["wins"], data["losses"], data["ties"]),
        "games_coached": data["wins"] + data["losses"] + data["ties"],
        "playoff_wins": data["playoff_wins"],
        "playoff_losses": data["playoff_losses"],
    } for season, data in sorted(season_records.items())]


def _career(seasons: list) -> dict:
    """Regular-season totals over _format_seasons rows."""
    return record_summary(*(sum(s[k] for s in seasons) for k in ("wins", "losses", "ties")))


def _win_score(seasons: list) -> float:
    """40-95 from the share of decided games won, playoffs included."""
    wins = sum(s["wins"] + s["playoff_wins"] for s in seasons)
    losses = sum(s["losses"] + s["playoff_losses"] for s in seasons)
    pct = round(wins / (wins + losses) * 100, 1) if wins + losses else 0
    return round(40 + (pct / 100) * 55, 1)


# A season's breakdown is final once the season is; until then it is a day old at most.
_BREAKDOWN_TTL = timedelta(days=1)


def breakdown_is_current(cached, season: int) -> bool:
    """Whether a cached coach_season_analytics row can still be served."""
    if cached is None or cached.computed_at is None:
        return False
    return (cached.computed_at >= datetime(season + 1, 3, 1)
            or datetime.utcnow() - cached.computed_at < _BREAKDOWN_TTL)


def _coaches_from_db(db: Session, seasons: Optional[List[int]] = None,
                     season_filter: Optional[int] = None) -> Optional[List[dict]]:
    """
    Return coach list from DB, or None if those seasons have no played games.
    """
    q = db.query(Schedule)
    if season_filter is not None:
        q = q.filter(Schedule.season == season_filter)
    elif seasons:
        q = q.filter(Schedule.season.in_(seasons))

    # Quick empty-check
    if not db.query(Schedule).limit(1).count():
        return None

    schedules = q.all()
    records = _build_coaching_records(schedules)
    if not records:
        return None

    max_season = db.query(func.max(Schedule.season)).scalar() or 0

    # Each coach's global latest season — unaffected by any request filter.
    # Two cheap GROUP BY queries (one per side) give the correct max even when
    # the caller has filtered schedules to a specific year window.
    coach_global_max: dict = {}
    for coach, ms in (
        db.query(Schedule.home_coach, func.max(Schedule.season))
        .filter(Schedule.home_coach.isnot(None))
        .group_by(Schedule.home_coach)
        .all()
    ):
        coach_global_max[coach] = max(coach_global_max.get(coach, 0), ms or 0)
    for coach, ms in (
        db.query(Schedule.away_coach, func.max(Schedule.season))
        .filter(Schedule.away_coach.isnot(None))
        .group_by(Schedule.away_coach)
        .all()
    ):
        coach_global_max[coach] = max(coach_global_max.get(coach, 0), ms or 0)

    result = []
    for coach, season_map in records.items():
        seasons_data = _format_seasons(season_map)
        result.append({
            "name": coach,
            "is_active": coach_global_max.get(coach, 0) == max_season,
            "career": _career(seasons_data),
            "seasons": seasons_data,
        })
    result.sort(key=lambda c: c["name"])
    return result


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get("/staff")
def get_coaching_staff(
    team: Optional[str] = Query(None, description="Filter by team abbreviation (e.g. KC)"),
):
    """Get current HC / OC / DC / STC for every NFL team via SportRadar."""
    client = get_sportradar_coaches_client()
    if client is None:
        return {
            "status": "success",
            "configured": False,
            "message": (
                "SportRadar API key not configured. "
                "Set the SPORTRADAR_API_KEY environment variable to enable this endpoint."
            ),
            "data": [],
        }

    try:
        staff = client.get_all_team_staff()
        if team:
            staff = [s for s in staff if s["team_abbr"].upper() == team.upper()]
        return {
            "status": "success",
            "configured": True,
            "total_teams": len(staff),
            "data": staff,
        }
    except Exception as e:
        logger.error(f"Error fetching coaching staff: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/")
def get_coaches(
    season: Optional[int] = Query(None, description="Filter by season"),
    years: Optional[List[int]] = Query(None, description="Years to load data for"),
    db: Session = Depends(get_db),
):
    """Get all available coaches with season-by-season records."""
    coaches = _coaches_from_db(db, seasons=years, season_filter=season)
    if coaches is not None:
        return {
            "status": "success",
            "total_coaches": len(coaches),
            "data": clean_data_for_json(coaches),
        }

    raise HTTPException(status_code=404, detail="No games on record for those seasons.")


@router.get("/{coach_name}/analysis")
def get_coach_analysis(
    coach_name: str,
    season: Optional[int] = Query(None),
    years: Optional[List[int]] = Query(None),
    db: Session = Depends(get_db),
):
    """Get coach season records and (when available) roster quality breakdown."""
    q = db.query(Schedule)
    if season is not None:
        q = q.filter(Schedule.season == season)
    elif years:
        q = q.filter(Schedule.season.in_(years))
    schedules = q.all()
    if schedules:
        records = _build_coaching_records(schedules)
        if coach_name not in records:
            raise HTTPException(status_code=404, detail=f"Coach '{coach_name}' not found")
        seasons_data = _format_seasons(records[coach_name])
        return {
            "status": "success",
            "coach": coach_name,
            "season": season,
            "seasons": clean_data_for_json(seasons_data),
            "offensive_analysis": {},
            "defensive_analysis": {},
        }

    raise HTTPException(status_code=404, detail="No games on record for those seasons.")


@router.get("/{coach_name}/grades")
def get_coach_grades(
    coach_name: str,
    season: Optional[int] = Query(None),
    years: Optional[List[int]] = Query(None),
    db: Session = Depends(get_db),
):
    """Get coaching performance grades derived from win rate."""
    q = db.query(Schedule)
    if season is not None:
        q = q.filter(Schedule.season == season)
    elif years:
        q = q.filter(Schedule.season.in_(years))
    schedules = q.all()
    if schedules:
        records = _build_coaching_records(schedules)
        if coach_name not in records:
            raise HTTPException(status_code=404, detail=f"Coach '{coach_name}' not found")

        seasons_data = _format_seasons(records[coach_name])
        grade_entries = []
        for entry in seasons_data:
            win_pct = entry["win_percentage"]
            win_score = _win_score([entry])
            letter = (
                "A+" if win_score >= 95 else "A" if win_score >= 90 else
                "A-" if win_score >= 85 else "B+" if win_score >= 80 else
                "B" if win_score >= 75 else "B-" if win_score >= 70 else
                "C+" if win_score >= 65 else "C" if win_score >= 60 else
                "C-" if win_score >= 55 else "D+" if win_score >= 50 else
                "D" if win_score >= 45 else "F"
            )
            grade_entries.append({
                "season": entry["season"],
                "teams": entry["teams"],
                "record": entry["record"],
                "win_percentage": win_pct,
                "win_score": win_score,
                "win_letter_grade": letter,
            })

        return {
            "status": "success",
            "coach": coach_name,
            "season": season,
            "grades": clean_data_for_json(grade_entries),
        }

    raise HTTPException(status_code=404, detail="No games on record for those seasons.")


@router.get("/{coach_name}/tendencies")
def get_coach_tendencies(
    coach_name: str,
    season: Optional[int] = Query(None, description="Season year, e.g. 2024"),
    db: Session = Depends(get_db),
):
    """
    Get play-calling tendencies for a coach derived from play-by-play data.

    Requires the play_by_play table to be populated (run the data loader first).
    Returns offensive and defensive aggregations plus sample plays for key situations.
    """
    # Find which (season, team) pairs this coach is associated with via schedules
    q = db.query(Schedule).filter(
        or_(Schedule.home_coach == coach_name, Schedule.away_coach == coach_name)
    )
    if season is not None:
        q = q.filter(Schedule.season == season)
    games = q.all()

    if not games:
        raise HTTPException(status_code=404, detail=f"Coach '{coach_name}' not found")

    # Build set of (season, team) pairs
    season_team_pairs: set = set()
    for g in games:
        if g.home_coach == coach_name:
            season_team_pairs.add((g.season, g.home_team))
        if g.away_coach == coach_name:
            season_team_pairs.add((g.season, g.away_team))

    results = []
    for s, team in sorted(season_team_pairs):
        try:
            offense = _compute_offense_tendencies(db, team, s)
            defense = _compute_defense_tendencies(db, team, s)
            fourth_down_sample = _sample_plays(db, team, s, "fourth_down")
            third_down_sample = _sample_plays(db, team, s, "third_down")
        except Exception as exc:
            logger.warning("PBP query failed for %s %s: %s", team, s, exc)
            return {"status": "no_data", "message": "PBP not yet loaded"}

        results.append({
            "coach": coach_name,
            "season": s,
            "team": team,
            "offense": offense,
            "defense": defense,
            "fourth_down_sample": fourth_down_sample,
            "third_down_sample": third_down_sample,
        })

    return {
        "status": "success",
        "coach": coach_name,
        "season": season,
        "data": clean_data_for_json(results),
    }


def _compute_offense_tendencies(db, team: str, season: int) -> dict:
    """Run offensive aggregation SQL for a team+season."""
    sql = text("""
        SELECT
            COUNT(*) FILTER (WHERE play_type IN ('pass', 'run')) AS total_plays,
            AVG(CASE WHEN play_type = 'pass' THEN 1.0 ELSE 0.0 END)
                FILTER (WHERE play_type IN ('pass', 'run')) AS pass_rate,
            AVG(epa) FILTER (WHERE play_type IN ('pass', 'run')) AS avg_epa_per_play,
            AVG(CASE WHEN play_type = 'pass' THEN 1.0 ELSE 0.0 END)
                FILTER (WHERE yardline_100 <= 20 AND play_type IN ('pass', 'run')) AS red_zone_pass_rate,
            COUNT(*) FILTER (WHERE fourth_down_converted = 1 OR fourth_down_failed = 1) AS fourth_down_attempts,
            AVG(CASE WHEN fourth_down_converted = 1 THEN 1.0 ELSE 0.0 END)
                FILTER (WHERE fourth_down_converted = 1 OR fourth_down_failed = 1) AS fourth_down_conv_rate,
            COUNT(*) FILTER (WHERE two_point_attempt = 1) AS two_point_attempts,
            AVG(CASE WHEN two_point_conv_result = 'success' THEN 1.0 ELSE 0.0 END)
                FILTER (WHERE two_point_attempt = 1) AS two_point_success_rate,
            AVG(CASE WHEN third_down_converted = 1 THEN 1.0 ELSE 0.0 END)
                FILTER (WHERE third_down_converted = 1 OR third_down_failed = 1) AS third_down_conv_rate
        FROM play_by_play
        WHERE posteam = :team AND season = :season
          AND play_type IN ('pass', 'run', 'no_play')
    """)
    row = db.execute(sql, {"team": team, "season": season}).mappings().first()

    # Pass rate by down
    down_sql = text("""
        SELECT down,
            AVG(CASE WHEN play_type = 'pass' THEN 1.0 ELSE 0.0 END) AS pass_rate
        FROM play_by_play
        WHERE posteam = :team AND season = :season
          AND play_type IN ('pass', 'run')
          AND down IS NOT NULL
        GROUP BY down
        ORDER BY down
    """)
    down_rows = db.execute(down_sql, {"team": team, "season": season}).mappings().all()
    pass_rate_by_down = {
        str(int(r["down"])): round(float(r["pass_rate"]), 3) if r["pass_rate"] is not None else None
        for r in down_rows
    }

    def _pct(v):
        return round(float(v), 3) if v is not None else None

    def _int(v):
        return int(v) if v is not None else 0

    return {
        "total_plays": _int(row["total_plays"]) if row else 0,
        "pass_rate": _pct(row["pass_rate"]) if row else None,
        "pass_rate_by_down": pass_rate_by_down,
        "avg_epa_per_play": _pct(row["avg_epa_per_play"]) if row else None,
        "red_zone_pass_rate": _pct(row["red_zone_pass_rate"]) if row else None,
        "fourth_down_attempts": _int(row["fourth_down_attempts"]) if row else 0,
        "fourth_down_conversion_rate": _pct(row["fourth_down_conv_rate"]) if row else None,
        "two_point_attempts": _int(row["two_point_attempts"]) if row else 0,
        "two_point_success_rate": _pct(row["two_point_success_rate"]) if row else None,
        "third_down_conversion_rate": _pct(row["third_down_conv_rate"]) if row else None,
    }


def _compute_defense_tendencies(db, team: str, season: int) -> dict:
    """Run defensive aggregation SQL for a team+season."""
    sql = text("""
        SELECT
            COUNT(*) FILTER (WHERE play_type IN ('pass', 'run')) AS total_plays,
            AVG(epa) FILTER (WHERE play_type IN ('pass', 'run')) AS avg_epa_allowed_per_play,
            AVG(CASE WHEN third_down_failed = 1 THEN 1.0 ELSE 0.0 END)
                FILTER (WHERE third_down_converted = 1 OR third_down_failed = 1) AS third_down_stop_rate,
            AVG(CASE WHEN touchdown = 1 THEN 1.0 ELSE 0.0 END)
                FILTER (WHERE yardline_100 <= 20 AND play_type IN ('pass', 'run')) AS red_zone_td_rate_allowed,
            AVG(CASE WHEN sack = 1 THEN 1.0 ELSE 0.0 END)
                FILTER (WHERE play_type IN ('pass', 'run')) AS sack_rate
        FROM play_by_play
        WHERE defteam = :team AND season = :season
          AND play_type IN ('pass', 'run', 'no_play')
    """)
    row = db.execute(sql, {"team": team, "season": season}).mappings().first()

    def _pct(v):
        return round(float(v), 3) if v is not None else None

    def _int(v):
        return int(v) if v is not None else 0

    return {
        "total_plays": _int(row["total_plays"]) if row else 0,
        "avg_epa_allowed_per_play": _pct(row["avg_epa_allowed_per_play"]) if row else None,
        "third_down_stop_rate": _pct(row["third_down_stop_rate"]) if row else None,
        "red_zone_td_rate_allowed": _pct(row["red_zone_td_rate_allowed"]) if row else None,
        "sack_rate": _pct(row["sack_rate"]) if row else None,
    }


def _sample_plays(db, team: str, season: int, situation: str) -> list:
    """Return up to 5 plays sorted by |epa| for a given situation."""
    if situation == "fourth_down":
        where_extra = "AND (fourth_down_converted = 1 OR fourth_down_failed = 1)"
    else:  # third_down
        where_extra = "AND (third_down_converted = 1 OR third_down_failed = 1)"

    sql = text(f"""
        SELECT "desc", yards_gained, epa, week, game_id
        FROM play_by_play
        WHERE posteam = :team AND season = :season
          AND play_type IN ('pass', 'run')
          {where_extra}
        ORDER BY ABS(epa) DESC
        LIMIT 5
    """)
    rows = db.execute(sql, {"team": team, "season": season}).mappings().all()
    return [
        {
            "desc": r["desc"],
            "yards_gained": r["yards_gained"],
            "epa": round(float(r["epa"]), 3) if r["epa"] is not None else None,
            "week": r["week"],
            "game_id": r["game_id"],
        }
        for r in rows
    ]


@router.get("/analytics/status")
def get_analytics_status(db: Session = Depends(get_db)):
    """
    Returns the status and progress of the most recent analytics computation job.

    During a running job, pct_complete reflects how far through the full
    coach+team+season backlog the job is (skipped/cached entries count as done).
    """
    job = (
        db.query(AnalyticsJobStatus)
        .filter(AnalyticsJobStatus.job_type == "coach_analytics")
        .order_by(AnalyticsJobStatus.id.desc())
        .first()
    )
    if job is None:
        return {
            "status": "no_job",
            "message": "No analytics job has been run yet. "
                       "Run the nfl-api-coach-analytics cronjob by hand to start.",
        }

    done = (job.processed_entries or 0) + (job.skipped_entries or 0)
    total = job.total_entries or 0
    pct = round(done / total * 100, 1) if total > 0 else 0.0

    return {
        "status": job.status,
        "pct_complete": pct,
        "processed": job.processed_entries,
        "skipped": job.skipped_entries,
        "failed": job.failed_entries,
        "total": total,
        "current_season": job.current_season,
        "current_coach": job.current_coach,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "updated_at": job.updated_at.isoformat() if job.updated_at else None,
    }


@router.get("/{coach_name}/breakdown")
def get_coach_breakdown(
    coach_name: str,
    season: Optional[int] = Query(None, description="Season year, e.g. 2024"),
    db: Session = Depends(get_db),
):
    """
    Full coaching breakdown from PBP data.

    Returns formation tendencies (shotgun %, no-huddle, play-action),
    personnel groupings (11/12/21 personnel frequency + EPA),
    run scheme (inside vs outside, direction breakdown),
    pass detail (air yards, depth zones, direction, scramble rate),
    defensive scheme (personnel groupings, blitz rate, box density),
    and derived strengths, weaknesses, and tendency labels.

    Requires the play_by_play table to be populated (run the data loader first).
    """
    from .coaching_pbp import (
        compute_formation_breakdown,
        compute_personnel_breakdown,
        compute_run_scheme,
        compute_pass_detail,
        compute_defense_scheme,
        compute_strengths_weaknesses,
    )

    q = db.query(Schedule).filter(
        or_(Schedule.home_coach == coach_name, Schedule.away_coach == coach_name)
    )
    if season is not None:
        q = q.filter(Schedule.season == season)
    games = q.all()

    if not games:
        raise HTTPException(status_code=404, detail=f"Coach '{coach_name}' not found")

    season_team_pairs: set = set()
    for g in games:
        if g.home_coach == coach_name:
            season_team_pairs.add((g.season, g.home_team))
        if g.away_coach == coach_name:
            season_team_pairs.add((g.season, g.away_team))

    import json

    # Check whether the analytics job is currently running (used for cache-miss responses)
    running_job = (
        db.query(AnalyticsJobStatus)
        .filter(
            AnalyticsJobStatus.job_type == "coach_analytics",
            AnalyticsJobStatus.status == "running",
        )
        .order_by(AnalyticsJobStatus.id.desc())
        .first()
    )

    results = []
    for s, team in sorted(season_team_pairs):
        # Cache lookup — instant if pre-computed
        cached = db.get(CoachSeasonAnalytics, (coach_name, s, team))
        if breakdown_is_current(cached, s):
            results.append(json.loads(cached.breakdown_json))
            continue

        # Cache miss: if the analytics job is running, return progress info
        # rather than attempting a slow real-time computation.
        if running_job is not None:
            done = (running_job.processed_entries or 0) + (running_job.skipped_entries or 0)
            total = running_job.total_entries or 0
            pct = round(done / total * 100, 1) if total > 0 else 0.0
            return {
                "status": "computing",
                "message": (
                    f"Analytics pre-computation is {pct}% complete "
                    f"(currently processing season {running_job.current_season}). "
                    f"Results will be cached once this entry is reached. "
                    f"Check /coaches/analytics/status for live progress."
                ),
                "pct_complete": pct,
                "current_season": running_job.current_season,
                "analytics_status_url": "/coaches/analytics/status",
            }

        try:
            offense_summary = _compute_offense_tendencies(db, team, s)
            defense_summary = _compute_defense_tendencies(db, team, s)
            formation = compute_formation_breakdown(db, team, s)
            personnel = compute_personnel_breakdown(db, team, s)
            run_scheme = compute_run_scheme(db, team, s)
            pass_detail = compute_pass_detail(db, team, s)
            def_scheme = compute_defense_scheme(db, team, s)
            fourth_sample = _sample_plays(db, team, s, "fourth_down")
            third_sample = _sample_plays(db, team, s, "third_down")
            insights = compute_strengths_weaknesses(
                offense_summary, defense_summary,
                formation, run_scheme, pass_detail, def_scheme,
            )
        except Exception as exc:
            import traceback
            logger.warning("Breakdown failed for %s %s %s: %s\n%s",
                           coach_name, team, s, exc, traceback.format_exc())
            return {"status": "no_data", "message": f"Computation failed: {type(exc).__name__}: {exc}"}

        result_entry = {
            "season": s,
            "team": team,
            "offense": {
                **offense_summary,
                "formation": formation,
                "personnel": personnel,
                "run_scheme": run_scheme,
                "passing": pass_detail,
                "fourth_down_sample": fourth_sample,
                "third_down_sample": third_sample,
            },
            "defense": {
                **defense_summary,
                "scheme": def_scheme,
            },
            "strengths": insights["strengths"],
            "weaknesses": insights["weaknesses"],
            "tendencies": insights["tendencies"],
        }

        # Write-through to cache
        try:
            db.merge(CoachSeasonAnalytics(
                coach_name=coach_name,
                season=s,
                team=team,
                breakdown_json=json.dumps(result_entry, default=str),
                computed_at=datetime.utcnow(),
            ))
            db.commit()
        except Exception:
            db.rollback()

        results.append(result_entry)

    return {
        "status": "success",
        "coach": coach_name,
        "season": season,
        "data": clean_data_for_json(results),
    }


@router.post("/compare")
def compare_coaches(
    coach_names: List[str],
    season: Optional[int] = Query(None),
    years: Optional[List[int]] = Query(None),
    db: Session = Depends(get_db),
):
    """Compare multiple coaches side by side."""
    q = db.query(Schedule)
    if season is not None:
        q = q.filter(Schedule.season == season)
    elif years:
        q = q.filter(Schedule.season.in_(years))
    schedules = q.all()
    if schedules:
        records = _build_coaching_records(schedules)
        missing = [c for c in coach_names if c not in records]
        if missing:
            raise HTTPException(status_code=404, detail=f"Coaches not found: {missing}")

        comparison_data = {}
        for coach in coach_names:
            seasons_data = _format_seasons(records[coach])
            career = _career(seasons_data)
            comparison_data[coach] = {
                "seasons": seasons_data,
                "overall_record": career["record"],
                "overall_win_percentage": career["win_percentage"],
                "win_score": _win_score(seasons_data),
            }

        return {
            "status": "success",
            "coaches": coach_names,
            "season": season,
            "comparison_matrix": clean_data_for_json({
                "win_percentage": {
                    c: {"score": comparison_data[c]["overall_win_percentage"],
                        "win_score": comparison_data[c]["win_score"]}
                    for c in coach_names
                }
            }),
            "detailed_data": clean_data_for_json(comparison_data),
        }

    raise HTTPException(status_code=404, detail="No games on record for those seasons.")
