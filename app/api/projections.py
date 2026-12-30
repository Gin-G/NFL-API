#!/usr/bin/env python3
"""
Projections API Router

Serves weekly fantasy projections (mean + floor/median/ceiling) from the
`player_projections` table, which is pre-computed by the
scripts.compute_projections job, plus the prospective accuracy record from
`projection_accuracy` (scripts.score_projections). Read-only and DB-only — no
model training happens at request time.
"""

import logging
import math
import os
from datetime import datetime, timedelta
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from database.models import (AnalyticsJobStatus, PlayerProjection,
                             PlayerProjectionVintage, ProjectionAccuracy,
                             ProjectionRun, ShadowProjection)
from database.session import get_db
from .utils import _orm_to_dict, get_current_nfl_season

logger = logging.getLogger(__name__)
router = APIRouter()


def _regular_stats(db, season: int) -> dict:
    """``{(week, player_id): actual fanduel points}`` for one regular season.

    Scored the same way the projections are, via ``api.utils.fanduel_points``,
    so a vintage MAE is comparable with every other accuracy number the service
    reports rather than being its own private scale.
    """
    from sqlalchemy import or_

    from database.models import PlayerStat

    from .utils import fanduel_points

    rows = db.query(PlayerStat).filter(
        PlayerStat.season == season,
        or_(PlayerStat.season_type == "REG", PlayerStat.season_type.is_(None)),
    ).all()
    out = {}
    for st in rows:
        vals = {c.name: getattr(st, c.name) for c in st.__table__.columns}
        out[(st.week, st.player_id)] = fanduel_points(vals)
    return out


def _run_for(db, season: int, week=None, as_of=None):
    """The run that produced these rows.

    A live row for week W came from the run that PUBLISHED W. An archived
    vintage came from the run that had `as_of` weeks of football behind it,
    whichever week that run published — which is why the two lookups differ.
    """
    q = db.query(ProjectionRun).filter(ProjectionRun.season == season)
    if as_of is not None:
        q = q.filter(ProjectionRun.as_of_week == as_of)
    elif week is not None:
        q = q.filter(ProjectionRun.week == week)
    else:
        return None          # a whole season spans many runs; none of them is it
    return q.order_by(ProjectionRun.id.desc()).first()


def _run_notes(run) -> list:
    """The conditions in words, so a board declares itself instead of leaving
    the reader to infer it from an absence."""
    notes = []
    if run.injury_source == "disabled":
        notes.append("Injuries were not applied to this run.")
    elif not run.injury_report_available:
        latest = run.injury_report_latest_week
        notes.append(
            f"No club had filed a week {run.week} injury report when this ran"
            + (f" (the feed ended at week {latest})" if latest else "")
            + f". The only injury signal was the {run.ir_players or 0} players on "
            "IR/PUP/Reserve, so anyone hurt during the week is projected healthy "
            "and his backup is projected as a backup."
        )
    if run.model_reused:
        notes.append(
            "Reused the model trained earlier in the week. No football had been "
            "played in between, so only the injuries and depth charts are newer."
        )
    if run.teams_frozen:
        notes.append(f"Left {run.teams_frozen} untouched: already kicked off.")
    return notes


def _run_summary(run) -> Optional[dict]:
    """One row of `projection_runs` as the API serves it."""
    if run is None:
        return None
    return {
        "run_id": run.id,
        "season": run.season,
        "week": run.week,
        "as_of_week": run.as_of_week,
        "computed_at": run.computed_at.isoformat() if run.computed_at else None,
        "job_id": run.job_id,
        "model": {
            "version": run.model_version,
            "reused": bool(run.model_reused),
            "training_min_season": run.training_min_season,
            "seeds": run.seeds,
            "epochs": run.epochs,
        },
        "injuries": {
            "source": run.injury_source,
            # The flag: had anybody filed for this week yet when the run went?
            "report_available": bool(run.injury_report_available),
            "report_rows": run.injury_report_rows,
            "report_latest_week": run.injury_report_latest_week,
            "report_players": run.injury_report_players,
            "ir_players": run.ir_players,
            "players_zeroed": run.players_zeroed,
            "backups_elevated": run.backups_elevated,
            "questionable": run.questionable,
        },
        "inputs": {
            "roster_source": run.roster_source,
            "roster_rows": run.roster_rows,
            "depth_chart_as_of": (run.depth_chart_as_of.isoformat()
                                  if run.depth_chart_as_of else None),
        },
        "output": {
            "projections_published": run.projections_published,
            "weeks_archived": run.weeks_archived,
            "teams_frozen": run.teams_frozen,
        },
        "notes": _run_notes(run),
    }


@router.get("/runs")
def get_projection_runs(
    season: Optional[int] = Query(None, description="Season (default: current)"),
    week: Optional[int] = Query(None, description="Only runs that published this week"),
    limit: int = Query(25, le=200),
    db: Session = Depends(get_db),
):
    """What each projection run could see, newest first.

    The projections cannot say this about themselves: a week where every club
    filed a clean injury report and a week where nobody had filed yet produce
    the same rows. The difference is systematic rather than random -- the cron
    runs Tuesday and Wednesday nights and clubs file on Wednesday -- so this is
    the record that says which kind of board a given week got.
    """
    season = season or get_current_nfl_season()
    q = db.query(ProjectionRun).filter(ProjectionRun.season == season)
    if week is not None:
        q = q.filter(ProjectionRun.week == week)
    runs = q.order_by(ProjectionRun.id.desc()).limit(limit).all()
    return {
        "status": "success" if runs else "no_data",
        "season": season,
        "week": week,
        "count": len(runs),
        "data": [_run_summary(r) for r in runs],
    }


@router.get("/")
def get_projections(
    season: Optional[int] = Query(None, description="Season (default: current)"),
    week: Optional[int] = Query(None, description="Week number"),
    position: Optional[str] = Query(None, description="QB/RB/WR/TE"),
    team: Optional[str] = Query(None, description="Team abbreviation"),
    as_of: Optional[int] = Query(
        None, description="Historical vintage: the projection as it stood with this "
                          "many completed weeks behind it (0 = preseason). Omit for "
                          "the current projection."),
    limit: int = Query(500, le=2000),
    db: Session = Depends(get_db),
):
    """Weekly projections, best-projected first. Filter by week/position/team.

    By default this serves the CURRENT projection for each week — the most recent
    reprojection. Pass `as_of=N` to read the archive instead and get the
    projection exactly as it stood when N weeks had been played, which is what
    makes "did week 10 look different in August than it did in week 9" answerable.
    """
    season = season or get_current_nfl_season()
    M = PlayerProjection if as_of is None else PlayerProjectionVintage
    q = db.query(M).filter(M.season == season)
    if as_of is not None:
        q = q.filter(M.as_of_week == as_of)
    if week is not None:
        q = q.filter(M.week == week)
    if position:
        q = q.filter(M.position == position.upper())
    if team:
        q = q.filter(M.team == team.upper())

    rows = q.order_by(M.projected_points.desc()).limit(limit).all()
    if not rows:
        return {
            "status": "no_data",
            "season": season,
            "week": week,
            "data": [],
            "message": (
                "No projections cached for this query. Run the projections job "
                "(the nfl-api-projections cronjob) or check /projections/status."
            ),
        }
    return {
        "status": "success",
        "season": season,
        "week": week,
        "as_of_week": as_of,
        "count": len(rows),
        # What the run behind these numbers could see. Null for a query that
        # spans several runs (no week), and for weeks projected before runs
        # were recorded.
        "provenance": _run_summary(_run_for(db, season, week=week, as_of=as_of)),
        "data": [_orm_to_dict(r) for r in rows],
    }


@router.get("/status")
def get_projections_status(db: Session = Depends(get_db)):
    """Status of the most recent projections pre-computation job."""
    job = (
        db.query(AnalyticsJobStatus)
        .filter(AnalyticsJobStatus.job_type == "projections")
        .order_by(AnalyticsJobStatus.id.desc())
        .first()
    )
    if job is None:
        return {"status": "no_job", "message": "No projections job has been run yet."}
    done = (job.processed_entries or 0) + (job.skipped_entries or 0)
    total = job.total_entries or 0
    # Capped: rows-vs-weeks mismatches in older job rows used to report 1500%.
    pct = round(min(done / total * 100, 100.0), 1) if total > 0 else 0.0
    return {
        "status": job.status,
        "job_id": job.id,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "updated_at": job.updated_at.isoformat() if job.updated_at else None,
        "total_entries": total,
        "processed_entries": job.processed_entries or 0,
        "failed_entries": job.failed_entries or 0,
        "pct_complete": pct,
        "current_season": job.current_season,
        "error_message": job.error_message,
    }


# A refresh costs a pod and a few minutes, and the endpoint is open, so it is
# rate limited rather than authenticated: one run at a time, and a quiet period
# after each. Tune with PROJECTION_REFRESH_COOLDOWN_MINUTES.
REFRESH_COOLDOWN = timedelta(minutes=int(os.getenv("PROJECTION_REFRESH_COOLDOWN_MINUTES", "15")))
# A job whose heartbeat stopped this long ago is treated as dead, not running,
# so a crashed pod cannot block refreshes forever.
RUN_HEARTBEAT_TIMEOUT = timedelta(hours=2)


def _latest_projection_job(db):
    return (db.query(AnalyticsJobStatus)
            .filter(AnalyticsJobStatus.job_type == "projections")
            .order_by(AnalyticsJobStatus.id.desc())
            .first())


def _refresh_state(db, now=None) -> dict:
    """Whether a refresh can start, and why not when it can't.

    Kubernetes is asked as well as the database: a job that was started two
    minutes ago is still installing its dependencies and has written no status
    row yet, and without that check a second press starts a second run.
    """
    from .k8s_jobs import active_projection_jobs

    now = now or datetime.utcnow()
    job = _latest_projection_job(db)
    state = {
        "can_refresh": True,
        "reason": None,
        "running": False,
        "queued": False,
        "job_status": job.status if job else None,
        "last_run_at": None,
        "retry_after_seconds": 0,
        "cooldown_minutes": int(REFRESH_COOLDOWN.total_seconds() // 60),
    }
    active = active_projection_jobs()
    if active:
        queued = not any(j["ready"] for j in active)
        state.update(
            can_refresh=False, running=True, queued=queued,
            reason=("A projections run is queued, waiting for room on the cluster."
                    if queued
                    else "A projections run is already going; watch /projections/status."))
        return state
    if job is None:
        return state

    beat = job.updated_at or job.started_at
    state["last_run_at"] = beat.isoformat() if beat else None
    if job.status == "running" and beat and now - beat < RUN_HEARTBEAT_TIMEOUT:
        state.update(can_refresh=False, running=True,
                     reason="A projections run is already going; watch /projections/status.")
        return state
    if job.status != "running" and beat:
        since = now - beat
        if since < REFRESH_COOLDOWN:
            wait = REFRESH_COOLDOWN - since
            state.update(can_refresh=False,
                         retry_after_seconds=int(wait.total_seconds()),
                         reason=(f"Projections were refreshed {int(since.total_seconds() // 60)} "
                                 f"minutes ago; try again in "
                                 f"{max(1, int(wait.total_seconds() // 60 + 1))} minutes."))
    return state


@router.get("/refresh")
def get_refresh_state(db: Session = Depends(get_db)):
    """Can a refresh start right now — what the button reads to enable itself."""
    return {"status": "success", **_refresh_state(db)}


@router.post("/refresh")
def refresh_projections(db: Session = Depends(get_db)):
    """Recompute this week's projections now, in a Kubernetes job.

    For the news that lands between scheduled runs — a Friday injury
    designation, a depth-chart change — rather than for new football: the run
    reuses the model already trained for this week (see
    scripts.compute_projections) and spends its few minutes on the projection.
    """
    from .k8s_jobs import JobStartError, start_projection_job

    state = _refresh_state(db)
    if not state["can_refresh"]:
        code = 409 if state["running"] else 429
        raise HTTPException(status_code=code, detail=state["reason"],
                            headers=({"Retry-After": str(state["retry_after_seconds"])}
                                     if state["retry_after_seconds"] else None))
    try:
        name = start_projection_job()
        # Claim the slot now. The job's own status row is minutes away (it
        # pip-installs TensorFlow first), and until it lands this placeholder is
        # what stops a second press starting a second run. compute_projections
        # marks leftover "running" rows interrupted when it starts, so this row
        # never outlives the run it stands for.
        db.add(AnalyticsJobStatus(
            job_type="projections", status="running", started_at=datetime.utcnow(),
            updated_at=datetime.utcnow(), current_coach=f"queued: {name}",
            total_entries=0, processed_entries=0))
        db.commit()
    except JobStartError as exc:
        logger.error("Refresh could not start: %s", exc)
        raise HTTPException(status_code=503,
                            detail=f"Could not start the projections job: {exc}")
    return {"status": "started", "job_name": name,
            "message": "Recomputing projections; follow /projections/status."}


@router.get("/shadow/compare")
def compare_shadow_board(
    season: Optional[int] = Query(None, description="Season (default: current)"),
    week: Optional[int] = Query(None, description="Week (default: the latest with shadow rows)"),
    variant: Optional[str] = Query(None, description="Challenger, e.g. min_season_2020"),
    limit: int = Query(20, le=500, description="Biggest disagreements to list"),
    db: Session = Depends(get_db),
):
    """How far apart the live board and a challenger are on a week nobody has played.

    /shadow/accuracy can only speak once a week is scored. This is readable the
    moment a run finishes, and answers the cheaper question: does the training
    window move the board at all, and where. Two models that agree to a tenth of
    a point are not a decision worth waiting on.
    """
    season = season or get_current_nfl_season()
    q = db.query(ShadowProjection).filter(ShadowProjection.season == season)
    if variant:
        q = q.filter(ShadowProjection.variant == variant)
    if week is None:
        weeks = [w for (w,) in db.query(ShadowProjection.week).filter(
            ShadowProjection.season == season).distinct().all()]
        if not weeks:
            return {"status": "no_data", "season": season,
                    "message": "No shadow projections recorded yet."}
        week = max(weeks)
    rows = q.filter(ShadowProjection.week == week).all()
    if not rows:
        return {"status": "no_data", "season": season, "week": week,
                "message": "No shadow projections for that week."}

    live = {r.player_id: r for r in db.query(PlayerProjection).filter(
        PlayerProjection.season == season, PlayerProjection.week == week).all()}

    out = []
    for name in sorted({r.variant for r in rows}):
        pairs = []
        for r in rows:
            if r.variant != name:
                continue
            l = live.get(r.player_id)
            if l is None or l.projected_points is None or r.projected_points is None:
                continue
            pairs.append((r.player_name, r.position, r.team,
                          float(l.projected_points), float(r.projected_points)))
        if not pairs:
            continue
        diffs = [s - l for _, _, _, l, s in pairs]
        n = len(diffs)
        mean_abs = sum(abs(d) for d in diffs) / n
        out.append({
            "variant": name,
            "n": n,
            "mean_abs_difference": round(mean_abs, 3),
            "mean_difference": round(sum(diffs) / n, 3),
            "max_abs_difference": round(max(abs(d) for d in diffs), 2),
            "correlation": _pearson([l for _, _, _, l, _ in pairs],
                                    [s for _, _, _, _, s in pairs]),
            "biggest_disagreements": [
                {"player_name": p, "position": pos, "team": t,
                 "live": round(l, 1), "shadow": round(sh, 1), "difference": round(sh - l, 1)}
                for p, pos, t, l, sh in sorted(
                    pairs, key=lambda x: -abs(x[4] - x[3]))[:limit]],
        })
    return {"status": "success", "season": season, "week": week,
            "count": len(out), "data": out}


@router.get("/shadow/accuracy")
def get_shadow_accuracy(
    season: Optional[int] = Query(None, description="Season (default: current)"),
    variant: Optional[str] = Query(None, description="One challenger, e.g. min_season_2025"),
    db: Session = Depends(get_db),
):
    """Live model vs each challenger, on football neither had seen.

    EXPERIMENTS #26 and #27 could only ask "would a different training window
    have been better" of finished seasons. The weekly job now also projects each
    upcoming week with a challenger (shadow_projections), and this grades both
    against the actuals already frozen in projection_accuracy — joined on
    player-week, so the two are scored on exactly the same players and the same
    stat lines, which is the whole point.

    `delta` is positive when the challenger is WORSE. Read it the way the ledger
    reads MAE: a few hundredths over a couple of weeks is noise.
    """
    season = season or get_current_nfl_season()

    scored = db.query(ProjectionAccuracy).filter(
        ProjectionAccuracy.season == season).all()
    if not scored:
        return {"status": "no_actuals", "season": season, "data": [],
                "message": "No scored weeks yet; the challenger cannot be graded."}
    live = {(r.week, r.player_id): (r.projected_points, r.actual_points) for r in scored}

    q = db.query(ShadowProjection).filter(ShadowProjection.season == season)
    if variant:
        q = q.filter(ShadowProjection.variant == variant)
    shadow_rows = q.all()
    if not shadow_rows:
        return {"status": "no_data", "season": season, "data": [],
                "message": ("No shadow projections recorded. The weekly job writes them "
                            "unless --shadow-min-season 0.")}

    buckets: dict = {}
    for row in shadow_rows:
        pair = live.get((row.week, row.player_id))
        if pair is None or row.projected_points is None:
            continue       # not scored: the player did not play, or the week is open
        live_proj, actual = pair
        by_variant = buckets.setdefault(row.variant, {})
        by_variant.setdefault(row.week, []).append(
            (float(row.projected_points), float(live_proj), float(actual)))

    def summarise(samples):
        n = len(samples)
        if not n:
            return None
        shadow_mae = sum(abs(s - a) for s, _, a in samples) / n
        live_mae = sum(abs(l - a) for _, l, a in samples) / n
        return {
            "n": n,
            "shadow_mae": round(shadow_mae, 3),
            "live_mae": round(live_mae, 3),
            "delta": round(shadow_mae - live_mae, 3),
            "shadow_bias": round(sum(s - a for s, _, a in samples) / n, 3),
            "live_bias": round(sum(l - a for _, l, a in samples) / n, 3),
        }

    data = []
    for name, weeks in sorted(buckets.items()):
        pooled = [s for samples in weeks.values() for s in samples]
        config_row = next((r for r in shadow_rows if r.variant == name), None)
        data.append({
            "variant": name,
            "config": config_row.config_json if config_row else None,
            "weeks_scored": sorted(weeks),
            "overall": summarise(pooled),
            "by_week": {str(w): summarise(s) for w, s in sorted(weeks.items())},
        })
    return {"status": "success", "season": season, "count": len(data), "data": data}


def _pearson(xs, ys) -> Optional[float]:
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0 or vy <= 0:
        return None
    return cov / math.sqrt(vx * vy)


def _accuracy_stats(rows) -> dict:
    """MAE / bias / correlation / band coverage for a set of scored rows, plus
    the naive trailing-average baseline they should be judged against."""
    if not rows:
        return {"n": 0}

    errors = [r.abs_error for r in rows if r.abs_error is not None]
    signed = [r.error for r in rows if r.error is not None]
    projected = [r.projected_points for r in rows if r.projected_points is not None
                 and r.actual_points is not None]
    actual = [r.actual_points for r in rows if r.projected_points is not None
              and r.actual_points is not None]
    banded = [r.in_band for r in rows if r.in_band is not None]
    naive = [r.naive_abs_error for r in rows if r.naive_abs_error is not None]

    out = {
        "n": len(rows),
        "mae": round(sum(errors) / len(errors), 3) if errors else None,
        # positive bias = we projected too high
        "bias": round(sum(signed) / len(signed), 3) if signed else None,
        "correlation": None,
        "mean_projected": round(sum(projected) / len(projected), 2) if projected else None,
        "mean_actual": round(sum(actual) / len(actual), 2) if actual else None,
        "band_coverage": round(sum(banded) / len(banded), 3) if banded else None,
        "naive_mae": round(sum(naive) / len(naive), 3) if naive else None,
        "naive_n": len(naive),
    }
    corr = _pearson(projected, actual)
    if corr is not None:
        out["correlation"] = round(corr, 3)
    if out["mae"] is not None and out["naive_mae"] is not None:
        # How much the model beats "just average his last 5 games". Backtests
        # put this near 0.05 — small, and the honest headline number.
        model_mae_on_naive_rows = sum(
            r.abs_error for r in rows if r.naive_abs_error is not None
        ) / len(naive)
        out["skill_over_naive"] = round(out["naive_mae"] - model_mae_on_naive_rows, 3)
    return out


@router.get("/accuracy")
def get_projection_accuracy(
    season: Optional[int] = Query(None, description="Season (default: current)"),
    week: Optional[int] = Query(None, description="Single week (default: all scored)"),
    position: Optional[str] = Query(None, description="QB/RB/WR/TE"),
    min_projected: float = Query(0.0, description="Only rows we projected at least this high"),
    db: Session = Depends(get_db),
):
    """How the projections actually did — scored after the fact, never re-scored.

    Unlike a backtest, every row here was computed before the game was played.
    Returns overall accuracy plus by-position and by-week breakdowns, each with
    the naive trailing-5-game baseline for comparison.
    """
    season = season or get_current_nfl_season()
    q = db.query(ProjectionAccuracy).filter(ProjectionAccuracy.season == season)
    if week is not None:
        q = q.filter(ProjectionAccuracy.week == week)
    if position:
        q = q.filter(ProjectionAccuracy.position == position.upper())
    if min_projected:
        q = q.filter(ProjectionAccuracy.projected_points >= min_projected)
    rows = q.all()

    if not rows:
        return {
            "status": "no_data",
            "season": season,
            "week": week,
            "message": (
                "No scored projections for this query. Projections are scored "
                "once a week's actuals load — run scripts.score_projections "
                "(the nfl-api-projection-accuracy cronjob)."
            ),
        }

    by_position, by_week = {}, {}
    for r in rows:
        by_position.setdefault(r.position or "UNK", []).append(r)
        by_week.setdefault(r.week, []).append(r)

    return {
        "status": "success",
        "season": season,
        "week": week,
        "overall": _accuracy_stats(rows),
        "by_position": {pos: _accuracy_stats(rs)
                        for pos, rs in sorted(by_position.items())},
        "by_week": {str(wk): _accuracy_stats(rs)
                    for wk, rs in sorted(by_week.items())},
        "weeks_scored": sorted(by_week),
        "last_scored_at": max(
            (r.scored_at for r in rows if r.scored_at), default=None
        ),
    }


@router.get("/accuracy/misses")
def get_projection_misses(
    season: Optional[int] = Query(None),
    week: Optional[int] = Query(None),
    position: Optional[str] = Query(None),
    direction: str = Query("both", description="over | under | both"),
    limit: int = Query(25, le=200),
    db: Session = Depends(get_db),
):
    """The biggest scored misses — where the model is wrong and in which
    direction. `over` = we projected too high, `under` = too low."""
    season = season or get_current_nfl_season()
    q = db.query(ProjectionAccuracy).filter(ProjectionAccuracy.season == season)
    if week is not None:
        q = q.filter(ProjectionAccuracy.week == week)
    if position:
        q = q.filter(ProjectionAccuracy.position == position.upper())
    if direction == "over":
        q = q.filter(ProjectionAccuracy.error > 0)
    elif direction == "under":
        q = q.filter(ProjectionAccuracy.error < 0)

    rows = q.order_by(ProjectionAccuracy.abs_error.desc()).limit(limit).all()
    if not rows:
        return {"status": "no_data", "season": season,
                "as_of_week": as_of, "data": []}
    return {
        "status": "success",
        "season": season,
        "direction": direction,
        "count": len(rows),
        "data": [_orm_to_dict(r) for r in rows],
    }


@router.get("/accuracy/status")
def get_accuracy_job_status(db: Session = Depends(get_db)):
    """Status of the most recent projection-scoring job."""
    job = (
        db.query(AnalyticsJobStatus)
        .filter(AnalyticsJobStatus.job_type == "projection_accuracy")
        .order_by(AnalyticsJobStatus.id.desc())
        .first()
    )
    if job is None:
        return {"status": "no_job",
                "message": "No projection-scoring job has been run yet."}
    return {
        "status": job.status,
        "job_id": job.id,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "updated_at": job.updated_at.isoformat() if job.updated_at else None,
        "season": job.current_season,
        "weeks_processed": job.total_entries or 0,
        "player_weeks_scored": job.processed_entries or 0,
        "already_scored": job.skipped_entries or 0,
        "error_message": job.error_message,
    }


@router.get("/player/{player_id}")
def get_player_projections(
    player_id: str,
    season: Optional[int] = Query(None),
    week: Optional[int] = Query(None),
    db: Session = Depends(get_db),
):
    """All cached projections for one player (most recent first)."""
    q = db.query(PlayerProjection).filter(PlayerProjection.player_id == player_id)
    if season is not None:
        q = q.filter(PlayerProjection.season == season)
    if week is not None:
        q = q.filter(PlayerProjection.week == week)
    rows = q.order_by(
        PlayerProjection.season.desc(), PlayerProjection.week.desc()
    ).all()
    if not rows:
        return {"status": "no_data", "player_id": player_id, "data": []}
    return {
        "status": "success",
        "player_id": player_id,
        "data": [_orm_to_dict(r) for r in rows],
    }


@router.get("/season/{season}")
def get_season_totals(
    season: int,
    position: Optional[str] = Query(None, description="Filter to QB/RB/WR/TE"),
    as_of: Optional[int] = Query(
        None, description="Season outlook as it stood after this many completed "
                          "weeks (0 = preseason). Omit for the current outlook."),
    limit: int = Query(300, le=2000),
    db: Session = Depends(get_db),
):
    """Season-long projected TOTALS per player: summed fantasy points and every
    component stat (passing/rushing/receiving yards, TDs, receptions, INTs) across all
    projected weeks, plus expected games and per-game rate. Sorted by total points.

    `games` is EXPECTED GAMES PLAYED — the availability weights summed, so an
    injury-prone starter reads below the number of weeks on his schedule.
    `ppg` divides by it, making it the rate when he is on the field rather than
    a rate diluted by the weeks he is projected to miss. `scheduled_weeks` is
    the raw count of projected weeks (17 for most: 18 minus the bye).

    Rows written before availability was persisted have no weight stored; those
    players fall back to games = scheduled_weeks, as before.

    `as_of=N` rebuilds the outlook as it stood once N weeks had been played. It
    is deliberately not "rows stamped N": by week 5 the archive holds nothing
    new for weeks 1-4, because played weeks are not reprojected. So each week
    contributes its LATEST vintage at or before N — week 3 keeps whatever was
    last believed about it, weeks 5-18 use the week-5 reprojection — which is
    what "the season as we saw it that morning" actually means.
    """
    from sqlalchemy import and_, func

    P = PlayerProjection
    if as_of is not None:
        V = PlayerProjectionVintage
        latest = (db.query(V.player_id.label("pid"), V.week.label("wk"),
                           func.max(V.as_of_week).label("mx"))
                  .filter(V.season == season, V.as_of_week <= as_of)
                  .group_by(V.player_id, V.week).subquery())
        P = V
    cols = {c: func.sum(getattr(P, c)) for c in (
        "passing_yards", "passing_tds", "passing_interceptions", "rushing_yards",
        "rushing_tds", "receiving_yards", "receptions", "receiving_tds")}
    q = (db.query(
            P.player_id, P.player_name, P.position, P.team,
            func.count(P.week).label("scheduled_weeks"),
            func.sum(P.exp_games).label("exp_games"),
            func.sum(P.projected_points).label("total_points"),
            func.sum(P.floor).label("floor_total"),
            func.sum(P.ceiling).label("ceiling_total"),
            *[v.label(k) for k, v in cols.items()],
         )
         # Weeks 19-22 are playoff games, which are not season totals.
         .filter(P.season == season, P.week <= 18)
         .group_by(P.player_id, P.player_name, P.position, P.team))
    if as_of is not None:
        q = q.join(latest, and_(P.player_id == latest.c.pid,
                                P.week == latest.c.wk,
                                P.as_of_week == latest.c.mx))
    if position:
        q = q.filter(P.position == position.upper())
    rows = q.order_by(func.sum(P.projected_points).desc()).limit(limit).all()
    if not rows:
        return {"status": "no_data", "season": season, "data": []}

    def r1(v):
        return round(float(v), 1) if v is not None else None

    def entry(r):
        # Expected games played, falling back to the week count for rows
        # written before availability was stored.
        games = float((r.exp_games if r.exp_games is not None else r.scheduled_weeks) or 0)
        total = float(r.total_points or 0)
        return {
            "player_id": r.player_id, "player_name": r.player_name,
            "position": r.position, "team": r.team,
            "games": r1(games), "scheduled_weeks": r.scheduled_weeks,
            "total_points": r1(total),
            "ppg": round(total / games, 1) if games > 0 else None,
            "floor_total": r1(r.floor_total), "ceiling_total": r1(r.ceiling_total),
            "passing_yards": r1(r.passing_yards), "passing_tds": r1(r.passing_tds),
            "interceptions": r1(r.passing_interceptions),
            "rushing_yards": r1(r.rushing_yards), "rushing_tds": r1(r.rushing_tds),
            "receiving_yards": r1(r.receiving_yards), "receptions": r1(r.receptions),
            "receiving_tds": r1(r.receiving_tds),
        }

    data = [entry(r) for r in rows]
    return {"status": "success", "season": season, "total": len(data), "data": data}


@router.get("/vintages/accuracy")
def get_vintage_accuracy(
    season: Optional[int] = Query(None, description="Season (default: current)"),
    position: Optional[str] = Query(None, description="Filter to QB/RB/WR/TE"),
    min_points: float = Query(
        5.0, description="Ignore player-weeks projected below this; the tail is "
                         "mostly inactives and swamps the averages."),
    db: Session = Depends(get_db),
):
    """Does a projection get better as the season feeds it?

    For every archived projection whose week has since been played, this scores
    the projection against the actual box score and buckets it by `lead_weeks`
    (week - as_of_week) — how far ahead it was looking. If the weekly
    reprojection is earning its compute, MAE falls as lead time shrinks.

    Buckets are also split by `basis`, and that split is not cosmetic: the rows
    come from three different pipelines and averaging across them would answer
    the wrong question.

      preseason       as_of_week 0 — the ESPN-roster path, with the rookie
                      prior, availability weighting, share model and simulator.
      current_week    the in-season projection for the upcoming week, left
                      exactly as production computes it (no game-environment
                      scaling). This is what the live board bets.
      extrapolated    an in-season projection for a LATER week: the same
                      matchup-neutral mean, scaled by that week's game
                      environment. No availability discount and no share model,
                      because both need the preseason ESPN depth charts.

    So `current_week` vs `extrapolated` at equal lead is a fair comparison of
    information; `preseason` vs either is a comparison of pipelines as much as
    of information, and should be read that way.
    """
    season = season or get_current_nfl_season()
    V = PlayerProjectionVintage
    # Four columns, not whole ORM objects: a finished season holds ~120k
    # vintages (171 week-projections x the player pool) and hydrating all of
    # them to read three floats is the difference between a fast endpoint and
    # a slow one.
    q = db.query(V.week, V.player_id, V.as_of_week, V.projected_points).filter(
        V.season == season, V.projected_points.isnot(None),
        V.projected_points >= min_points)
    if position:
        q = q.filter(V.position == position.upper())
    vintages = q.all()
    if not vintages:
        return {"status": "no_data", "season": season, "data": [],
                "message": "No archived projections yet for this season."}

    stats = _regular_stats(db, season)
    if not stats:
        return {"status": "no_actuals", "season": season, "data": [],
                "message": "No actuals stored yet; nothing to score against."}

    buckets: dict = {}
    for v in vintages:
        actual = stats.get((v.week, v.player_id))
        if actual is None:
            continue                      # week not played, or player didn't
        as_of = v.as_of_week or 0
        lead = v.week - as_of
        if lead < 1:
            continue                      # a projection of an already-played week
        basis = ("preseason" if as_of == 0
                 else "current_week" if lead == 1 else "extrapolated")
        b = buckets.setdefault((basis, lead), {"n": 0, "abs": 0.0, "err": 0.0})
        e = v.projected_points - actual
        b["n"] += 1
        b["abs"] += abs(e)
        b["err"] += e

    if not buckets:
        return {"status": "no_overlap", "season": season, "data": [],
                "message": "Archived projections and actuals do not overlap yet."}
    data = [{"basis": basis,
             "lead_weeks": lead,
             "n": b["n"],
             "mae": round(b["abs"] / b["n"], 2),
             "bias": round(b["err"] / b["n"], 2)}
            for (basis, lead), b in sorted(buckets.items())]
    return {"status": "success", "season": season, "position": position,
            "count": sum(b["n"] for b in buckets.values()), "data": data}


@router.get("/vintages/{player_id}")
def get_player_vintages(
    player_id: str,
    season: Optional[int] = Query(None, description="Season (default: current)"),
    week: Optional[int] = Query(None, description="Single week (default: all)"),
    db: Session = Depends(get_db),
):
    """Every projection ever made for this player, by week and vintage.

    The shape is a week -> list of vintages, oldest first, so a single response
    shows how the model's view of one player-week moved as the season went on.
    """
    season = season or get_current_nfl_season()
    V = PlayerProjectionVintage
    q = db.query(V).filter(V.season == season, V.player_id == player_id)
    if week is not None:
        q = q.filter(V.week == week)
    rows = q.order_by(V.week, V.as_of_week).all()
    if not rows:
        return {"status": "no_data", "season": season, "player_id": player_id,
                "data": {}}
    out: dict = {}
    for r in rows:
        out.setdefault(str(r.week), []).append(_orm_to_dict(r))
    return {"status": "success", "season": season, "player_id": player_id,
            "player_name": rows[-1].player_name, "weeks": len(out), "data": out}
