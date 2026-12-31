"""One visitor's request must not stop the API for the others.

On 2026-12-31 a single GET /players/grades took the pod past its 1 GB and the
site was down until it restarted. What did it was a season of play-by-play
downloaded into the web process, so these hold the ways in shut.
"""
import inspect
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from database.models import PlayerRoster, PlayerSeasonAnalytics, PlayerStat

SEASON = 2017  # nobody else's in this suite


@pytest.fixture
def no_downloads():
    def refuse(*_, **__):
        raise AssertionError("downloaded a season to answer a request")
    with patch.multiple("nflreadpy", load_pbp=refuse, load_player_stats=refuse, load_rosters_weekly=refuse), \
         patch("api.players.load_rosters_weekly", refuse):
        yield


@pytest.fixture
def season(db_session):
    db_session.add_all([
        PlayerStat(player_id="p1", season=SEASON, week=1, position="QB", recent_team="KC"),
        PlayerRoster(player_id="p1", season=SEASON, week=1, position="QB", team="KC")])
    db_session.flush()
    yield
    db_session.rollback()


@pytest.mark.parametrize("path, empty", [
    (f"/players/stats?season={SEASON}&team=ZZZ", True), (f"/players/rosters?season={SEASON}&team=ZZZ", True),
    (f"/players/nobody?season={SEASON}", False)])
def test_a_filter_that_matches_nobody_is_an_answer(client, season, no_downloads, path, empty):
    response = client.get(path)
    assert response.json().get("data") == [] if empty else response.status_code == 404


def test_a_week_not_played_yet_has_no_plays(no_downloads):
    from api.utils import _PBP_OPP_COLUMNS, _PBP_OPP_OPTIONAL, load_pbp_df
    columns = _PBP_OPP_COLUMNS + _PBP_OPP_OPTIONAL
    # Its own database: the suite's is shared, and other files build this table too.
    with Session(create_engine("sqlite://")) as db:
        db.execute(text(
            f"CREATE TABLE play_by_play (season INTEGER, season_type TEXT, {', '.join(columns)})"))
        db.execute(text(
            f"INSERT INTO play_by_play (season, season_type, week, play_type) VALUES ({SEASON}, 'REG', 1, 'run')"))
        assert len(load_pbp_df(db, SEASON, week=1)) == 1
        later = load_pbp_df(db, SEASON, week=2)
        assert later.empty and set(columns) == set(later.columns)


def test_the_old_grader_is_gone(client, season, no_downloads):
    assert client.get(f"/players/grades?season={SEASON}").status_code == 404


def test_slow_work_never_runs_on_the_event_loop():
    """An `async def` endpoint that queries or solves holds up every request."""
    from main import app
    waiting = {r.path for r in app.routes
               if r.path not in ("/", "/health") and getattr(r, "tags", None) is not None
               and inspect.iscoroutinefunction(getattr(r, "endpoint", None))}
    assert {p for p in waiting if not p.startswith(("/dashboard", "/docs", "/redoc", "/openapi"))} == set()


def test_worker_threads_are_limited(client):
    import anyio
    import anyio.to_thread
    import main

    async def tokens():
        await main.limit_worker_threads()
        return anyio.to_thread.current_default_thread_limiter().total_tokens
    assert anyio.run(tokens) == main.WORKER_THREADS


def test_large_answers_are_compressed(client):
    assert client.get("/openapi.json", headers={"Accept-Encoding": "gzip"}).headers["content-encoding"] == "gzip"


def test_a_refresh_replaces_the_season(db_session):
    """A player traded in October is one row, under his new club."""
    from scripts import compute_player_analytics as job
    blob = lambda team: {"p1": {"player_name": "P One", "position": "WR", "team": team, "receiving": {"targets": 9}}}
    rows = lambda: db_session.query(PlayerSeasonAnalytics).filter_by(season=SEASON)
    try:
        with patch.object(job, "_pbp_loaded", return_value=True), patch.object(job, "_compute_season") as compute:
            compute.return_value = blob("LV")
            assert job.refresh_season(db_session, SEASON) == 1
            compute.return_value = blob("GB")
            job.refresh_season(db_session, SEASON)
            assert [r.team for r in rows()] == ["GB"]
            compute.return_value = {}
            job.refresh_season(db_session, SEASON)  # nothing computed: keep what is there
        assert rows().count() == 1
    finally:
        rows().delete()
        db_session.commit()
