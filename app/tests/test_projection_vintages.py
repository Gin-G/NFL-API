#!/usr/bin/env python3
"""Tests for the projection vintage archive.

`player_projections` answers "what do we think about week 10"; the vintage
archive answers "what did we think about week 10 in August, and did the extra
football help". The tests that matter here are the ones that prove the second
table is not quietly the first: that reprojecting a week REPLACES the current
row while ADDING a vintage, and that nothing already archived moves.
"""

from datetime import datetime

import pytest

from database.models import (PlayerProjection, PlayerProjectionVintage,
                             PlayerStat)


@pytest.fixture(autouse=True)
def _clean(db_session):
    db_session.query(PlayerProjection).delete()
    db_session.query(PlayerProjectionVintage).delete()
    db_session.query(PlayerStat).delete()
    db_session.commit()
    yield


def _vintage(db, **kw):
    defaults = dict(
        season=2025, week=10, player_id="00-0000001", as_of_week=0,
        player_name="Test RB", position="RB", team="DAL",
        projected_points=15.0, floor=6.0, median=14.0, ceiling=25.0,
        rushing_yards=70.0, prediction_type="veteran_ml",
        model_version="1.2.1", computed_at=datetime.utcnow(),
    )
    defaults.update(kw)
    db.add(PlayerProjectionVintage(**defaults))
    db.commit()


class TestVintageKey:
    def test_same_week_holds_multiple_vintages(self, db_session):
        """The whole point: week 10 keeps its August row when week 9 reprojects it."""
        _vintage(db_session, as_of_week=0, projected_points=15.0)
        _vintage(db_session, as_of_week=9, projected_points=21.0)
        rows = db_session.query(PlayerProjectionVintage).filter(
            PlayerProjectionVintage.week == 10).all()
        assert len(rows) == 2
        assert sorted(r.projected_points for r in rows) == [15.0, 21.0]

    def test_same_vintage_merges_rather_than_duplicating(self, db_session):
        """Re-running one vintage corrects it in place; it does not stack."""
        _vintage(db_session, as_of_week=3, projected_points=15.0)
        db_session.merge(PlayerProjectionVintage(
            season=2025, week=10, player_id="00-0000001", as_of_week=3,
            projected_points=17.0))
        db_session.commit()
        rows = db_session.query(PlayerProjectionVintage).filter(
            PlayerProjectionVintage.as_of_week == 3).all()
        assert len(rows) == 1
        assert rows[0].projected_points == 17.0


class TestAsOfQuery:
    def test_as_of_reads_the_archive_not_the_live_table(self, client, db_session):
        """`as_of` must not silently fall through to the current projection."""
        db_session.add(PlayerProjection(
            season=2025, week=10, player_id="00-0000001", player_name="Test RB",
            position="RB", team="DAL", projected_points=99.0))
        _vintage(db_session, as_of_week=0, projected_points=15.0)
        db_session.commit()

        live = client.get("/projections/?season=2025&week=10").json()
        assert live["data"][0]["projected_points"] == 99.0
        assert live["as_of_week"] is None

        old = client.get("/projections/?season=2025&week=10&as_of=0").json()
        assert old["as_of_week"] == 0
        assert old["data"][0]["projected_points"] == 15.0

    def test_unknown_vintage_is_no_data(self, client, db_session):
        _vintage(db_session, as_of_week=0)
        body = client.get("/projections/?season=2025&week=10&as_of=7").json()
        assert body["status"] == "no_data"


class TestSeasonAsOf:
    def test_season_total_uses_latest_vintage_at_or_before(self, client, db_session):
        """Weeks already played are never reprojected, so an `as_of=5` season
        outlook has to carry week 2's last-known row forward rather than
        dropping the week entirely."""
        # Week 2 was last projected before the season; week 10 got refreshed.
        _vintage(db_session, week=2, as_of_week=0, projected_points=10.0)
        _vintage(db_session, week=10, as_of_week=0, projected_points=10.0)
        _vintage(db_session, week=10, as_of_week=5, projected_points=30.0)

        body = client.get("/projections/season/2025?as_of=5").json()
        assert body["status"] == "success"
        row = body["data"][0]
        # week 2 @ as_of 0 (10) + week 10 @ as_of 5 (30) — NOT week 10 @ 0.
        assert row["total_points"] == pytest.approx(40.0)

    def test_season_total_ignores_vintages_from_the_future(self, client, db_session):
        _vintage(db_session, week=10, as_of_week=0, projected_points=10.0)
        _vintage(db_session, week=10, as_of_week=9, projected_points=99.0)
        body = client.get("/projections/season/2025?as_of=5").json()
        assert body["data"][0]["total_points"] == pytest.approx(10.0)


class TestTrajectory:
    def test_groups_by_week_oldest_first(self, client, db_session):
        _vintage(db_session, week=10, as_of_week=9, projected_points=21.0)
        _vintage(db_session, week=10, as_of_week=0, projected_points=15.0)
        body = client.get("/projections/vintages/00-0000001?season=2025").json()
        assert body["status"] == "success"
        assert [v["as_of_week"] for v in body["data"]["10"]] == [0, 9]

    def test_accuracy_route_is_not_read_as_a_player_id(self, client):
        """/vintages/accuracy is declared first; if that ordering is ever lost
        this returns a player trajectory for a player named 'accuracy'."""
        body = client.get("/projections/vintages/accuracy?season=2025").json()
        assert "lead_weeks" not in str(body.get("player_id", ""))
        assert body["status"] in ("no_data", "no_actuals", "no_overlap", "success")
        assert "player_id" not in body


class TestVintageAccuracy:
    def test_buckets_by_basis_and_lead(self, client, db_session):
        db_session.add(PlayerStat(
            season=2025, week=10, player_id="00-0000001", season_type="REG",
            rushing_yards=100.0, rushing_tds=1.0))
        db_session.commit()
        # Preseason (lead 10) and an in-season extrapolation (lead 5).
        _vintage(db_session, week=10, as_of_week=0, projected_points=15.0)
        _vintage(db_session, week=10, as_of_week=5, projected_points=17.0)

        body = client.get("/projections/vintages/accuracy?season=2025").json()
        assert body["status"] == "success"
        got = {(r["basis"], r["lead_weeks"]) for r in body["data"]}
        assert ("preseason", 10) in got
        assert ("extrapolated", 5) in got

    def test_skips_weeks_with_no_actuals(self, client, db_session):
        _vintage(db_session, week=10, as_of_week=0, projected_points=15.0)
        body = client.get("/projections/vintages/accuracy?season=2025").json()
        assert body["status"] in ("no_actuals", "no_overlap")
        assert body["data"] == []


class TestComputeRunWritesBothTables:
    """Execute `run()` end-to-end against stubs.

    The API tests above all pass if the compute script never writes a vintage at
    all — they only prove the read path works once rows exist. This is the test
    that fails if `_write_week` forgets the archive, if the in-season path still
    writes one week, or if `as_of_week` is stamped wrong. It runs the real
    function; only the model and the network are replaced.
    """

    @pytest.fixture
    def stub_nfl_projections(self, monkeypatch):
        import sys
        import types

        import pandas as pd

        base = pd.DataFrame({
            "player_id": ["00-0000001", "00-0000002"],
            "player_name": ["RB One", "WR Two"],
            "position": ["RB", "WR"],
            "team": ["DAL", "PHI"],
            "fanduel_fantasy_points": [15.0, 12.0],
            "floor": [6.0, 4.0], "projection_median": [14.0, 11.0],
            "ceiling": [25.0, 20.0],
            "rushing_yards": [70.0, 0.0], "receiving_yards": [10.0, 80.0],
            "receptions": [2.0, 6.0], "prediction_type": ["veteran_ml"] * 2,
        })

        calls = []

        built = []

        class FakeService:
            def __init__(self, **kw):
                built.append(kw)

            def project(self, season, week, as_frame=True, **kw):
                calls.append(kw)
                return base.copy()

        mod = types.ModuleType("nfl_projections")
        mod.__version__ = "9.9.9"
        mod.ProjectionService = FakeService
        mod.calls = calls           # every project() call's keyword arguments
        mod.built = built           # every ProjectionService(...) construction
        ds = types.ModuleType("nfl_projections.dataset")
        # The dataset must REACH the target season, or `use_espn` flips true and
        # run() takes the preseason ESPN-roster path instead of the in-season one.
        ds.build_dataset = lambda output_path=None: pd.DataFrame(
            {"season": [2024, 2025], "week": [1, 2]})
        mod.dataset = ds
        monkeypatch.setitem(sys.modules, "nfl_projections", mod)
        monkeypatch.setitem(sys.modules, "nfl_projections.dataset", ds)
        # No network in tests: nothing has kicked off unless a test says so.
        from scripts import compute_projections as cp
        monkeypatch.setattr(cp, "_kicked_off_teams", lambda season, week: set())

        # Stubbing the PARENT module does not stub its submodules. `run()`
        # reaches the optional layers as `from nfl_projections import ratings`,
        # and CPython's IMPORT_FROM falls back to sys.modules["nfl_projections.
        # ratings"] when the parent has no such attribute -- so an earlier test
        # module that imported the real package leaves those submodules
        # resolvable THROUGH the stub. Both test_coverage.py and test_trenches.py
        # register `.ratings` that way (`from .ratings import to_grade`), and
        # test_coverage.py is the one that sorts before this file. The layers
        # then run for real against live data, the published mean comes back
        # multiplier-adjusted, and these tests fail or pass on collection ORDER
        # rather than on anything they assert.
        #
        # So neutralise the layers here, at the four places that fetch and the
        # one that rewrites the quantiles. Each already has a documented
        # "unavailable -> skip" path, which is the behaviour being pinned: these
        # tests are about the vintage archive, and a test that wants a layer
        # switches it back on itself (see the environment/simulator test).
        monkeypatch.setattr(cp, "_game_environments", lambda season: None)
        monkeypatch.setattr(cp, "_position_budgets", lambda history: None)
        monkeypatch.setattr(cp, "_predict_shares",
                            lambda history, depth, season: None)
        monkeypatch.setattr(cp, "_fit_games", lambda history, season: (None, None))
        monkeypatch.setattr(cp, "_apply_simulator",
                            lambda frame, history, week: None)
        return base

    def test_projects_remaining_weeks_into_both_tables(
            self, db_session, stub_nfl_projections, monkeypatch):
        from database.models import AnalyticsJobStatus
        from scripts import compute_projections as cp

        # Week 5 is next, four weeks are in the books, season ends at week 7.
        monkeypatch.setattr(cp, "_completed_weeks", lambda season, when=None: 4)
        monkeypatch.setattr(cp, "_final_week", lambda season: 7)

        job = AnalyticsJobStatus(job_type="projections", status="pending")
        db_session.add(job)
        db_session.commit()

        cp.run(db_session, 2025, 5, epochs=1, job=job)

        live = db_session.query(PlayerProjection).filter(
            PlayerProjection.season == 2025).all()
        arch = db_session.query(PlayerProjectionVintage).filter(
            PlayerProjectionVintage.season == 2025).all()

        # The archive gets weeks 5, 6 and 7 — the whole remaining season.
        assert sorted({r.week for r in arch}) == [5, 6, 7]
        assert len(arch) == 6                  # two players x three weeks
        # But only the upcoming week is PUBLISHED. Weeks 6-7 are built without
        # the availability and share models, so publishing them would strip the
        # availability weighting out of the season-totals endpoint.
        assert sorted({r.week for r in live}) == [5]
        assert len(live) == 2
        # Every archived row is stamped with the football behind it.
        assert {r.as_of_week for r in arch} == {4}

    def test_reprojection_adds_a_vintage_without_destroying_the_old_one(
            self, db_session, stub_nfl_projections, monkeypatch):
        from database.models import AnalyticsJobStatus
        from scripts import compute_projections as cp

        monkeypatch.setattr(cp, "_final_week", lambda season: 6)
        job = AnalyticsJobStatus(job_type="projections", status="pending")
        db_session.add(job)
        db_session.commit()

        # Preseason run, then a run with four weeks played.
        monkeypatch.setattr(cp, "_completed_weeks", lambda season, when=None: 0)
        cp.run(db_session, 2025, 5, epochs=1, job=job)
        monkeypatch.setattr(cp, "_completed_weeks", lambda season, when=None: 4)
        cp.run(db_session, 2025, 5, epochs=1, job=job)

        wk6 = db_session.query(PlayerProjectionVintage).filter(
            PlayerProjectionVintage.season == 2025,
            PlayerProjectionVintage.week == 6,
            PlayerProjectionVintage.player_id == "00-0000001").all()
        assert sorted(v.as_of_week for v in wk6) == [0, 4]
        # Week 6 was never the upcoming week in either run, so nothing was
        # published for it — the archive grew, the live table did not.
        live = db_session.query(PlayerProjection).filter(
            PlayerProjection.season == 2025, PlayerProjection.week == 6).all()
        assert live == []

    def test_backfill_archives_preexisting_rows_before_they_are_overwritten(
            self, db_session, stub_nfl_projections, monkeypatch):
        from database.models import AnalyticsJobStatus
        from scripts import compute_projections as cp

        # An August season-long row that predates the archive entirely.
        db_session.add(PlayerProjection(
            season=2025, week=6, player_id="00-0000001", player_name="RB One",
            position="RB", team="DAL", projected_points=11.0,
            computed_at=datetime(2025, 8, 11, 3, 0)))
        db_session.commit()

        # Faithful stub: the backfill dates each existing row from its own
        # computed_at, and a stub that ignores `when` would file the August row
        # under the CURRENT vintage, where the fresh write then lands on top of
        # it — hiding exactly the data loss this test exists to catch.
        monkeypatch.setattr(cp, "_completed_weeks",
                            lambda season, when=None: 0 if when is not None
                            and when < datetime(2025, 9, 1) else 4)
        monkeypatch.setattr(cp, "_final_week", lambda season: 6)
        job = AnalyticsJobStatus(job_type="projections", status="pending")
        db_session.add(job)
        db_session.commit()

        cp.run(db_session, 2025, 5, epochs=1, job=job)

        wk6 = db_session.query(PlayerProjectionVintage).filter(
            PlayerProjectionVintage.season == 2025,
            PlayerProjectionVintage.week == 6,
            PlayerProjectionVintage.player_id == "00-0000001").all()
        by_asof = {v.as_of_week: v.projected_points for v in wk6}
        # The August projection was captured as its own vintage before the run
        # touched anything.
        assert by_asof[0] == 11.0, "the pre-existing August row was lost"
        assert by_asof[4] == 15.0, "the fresh run should be its own vintage"
        # And because week 6 is not the upcoming week, the August row is still
        # the one being SERVED — this job only added a record.
        still_live = db_session.query(PlayerProjection).filter(
            PlayerProjection.season == 2025, PlayerProjection.week == 6,
            PlayerProjection.player_id == "00-0000001").one()
        assert still_live.projected_points == 11.0

    def test_in_season_run_keeps_the_rookie_prior_and_injuries(
            self, db_session, stub_nfl_projections, monkeypatch):
        import sys

        from database.models import AnalyticsJobStatus
        from scripts import compute_projections as cp

        monkeypatch.setattr(cp, "_completed_weeks", lambda season, when=None: 1)
        monkeypatch.setattr(cp, "_final_week", lambda season: 2)
        job = AnalyticsJobStatus(job_type="projections", status="pending")
        db_session.add(job)
        db_session.commit()

        cp.run(db_session, 2025, 2, epochs=1, job=job)

        (kw,) = sys.modules["nfl_projections"].calls
        # Rookies have one game at most in week 2; the network needs two, so
        # without the prior every first-year player vanishes from the board.
        assert kw.get("rookie_fallback") is True
        # In season the injury report is real information: nothing turns it off,
        # and nflverse rosters, not the preseason ESPN frames, are used.
        assert kw.get("use_injuries", True) is True
        assert "rosters" not in kw and "depth_charts" not in kw

    def test_upcoming_week_gets_its_environment_and_simulator(
            self, db_session, stub_nfl_projections, monkeypatch):
        import pandas as pd

        from database.models import AnalyticsJobStatus
        from scripts import compute_projections as cp

        env = pd.DataFrame({"week": [5, 5, 6, 6], "team": ["DAL", "PHI", "DAL", "PHI"],
                            "env_mult": [1.10, 0.90, 1.0, 1.0]})
        monkeypatch.setattr(cp, "_game_environments", lambda season: env)
        simulated = []
        monkeypatch.setattr(cp, "_apply_simulator",
                            lambda frame, history, week: simulated.append(week))
        monkeypatch.setattr(cp, "_completed_weeks", lambda season, when=None: 4)
        monkeypatch.setattr(cp, "_final_week", lambda season: 6)
        job = AnalyticsJobStatus(job_type="projections", status="pending")
        db_session.add(job)
        db_session.commit()

        cp.run(db_session, 2025, 5, epochs=1, job=job)

        live = {r.player_id: r.projected_points for r in db_session.query(
            PlayerProjection).filter(PlayerProjection.season == 2025,
                                     PlayerProjection.week == 5)}
        # The published week used to go out matchup-neutral: 15.0 and 12.0.
        assert live["00-0000001"] == pytest.approx(16.5)
        assert live["00-0000002"] == pytest.approx(10.8)
        assert simulated == [5, 6]

    def test_run_reuses_a_matching_cache_instead_of_training(
            self, db_session, stub_nfl_projections, monkeypatch, tmp_path):
        import sys

        from database.models import AnalyticsJobStatus
        from scripts import compute_projections as cp

        monkeypatch.setattr(cp, "_completed_weeks", lambda season, when=None: 4)
        monkeypatch.setattr(cp, "_final_week", lambda season: 5)
        # Built the way run() builds it — the key carries the training window
        # now, so that a shadow run cannot pick up the live model by mistake.
        # With four weeks of 2025 in the stub dataset, the live window IS 2025.
        cp._save_model(str(tmp_path),
                       cp._cache_key(2025, 4, None, 1, min_season=2025),
                       TestModelCache.FakeService())
        job = AnalyticsJobStatus(job_type="projections", status="pending")
        db_session.add(job)
        db_session.commit()

        cp.run(db_session, 2025, 5, epochs=1, job=job, model_cache=str(tmp_path))

        # The stub service records how it was built: loaded, not trained.
        (built,) = sys.modules["nfl_projections"].built
        assert built["model_dir"] and built["quantile_model_dir"]
        assert "epochs" not in built

    def test_incomplete_previous_week_is_refused_before_training(
            self, db_session, stub_nfl_projections, monkeypatch):
        import sys

        from database.models import AnalyticsJobStatus
        from scripts import compute_projections as cp

        monkeypatch.setattr(cp, "_teams_missing_stats", lambda df, season: (4, ["DEN", "KC"]))
        job = AnalyticsJobStatus(job_type="projections", status="pending")
        db_session.add(job)
        db_session.commit()

        cp.run(db_session, 2025, 5, epochs=1, job=job)

        assert job.status == "failed"
        assert "DEN, KC" in job.error_message
        assert sys.modules["nfl_projections"].calls == []      # never projected
        assert db_session.query(PlayerProjection).count() == 0  # nothing published


    def test_teams_already_playing_keep_their_pregame_projection(
            self, db_session, stub_nfl_projections, monkeypatch):
        from database.models import AnalyticsJobStatus
        from scripts import compute_projections as cp

        # PHI kicked off Wednesday; the Wednesday-night run lands after it.
        db_session.add(PlayerProjection(
            season=2025, week=5, player_id="00-0000002", player_name="WR Two",
            position="WR", team="PHI", projected_points=9.0,
            computed_at=datetime(2025, 10, 1, 20, 0)))
        db_session.commit()
        monkeypatch.setattr(cp, "_kicked_off_teams", lambda season, week: {"PHI"})
        monkeypatch.setattr(cp, "_completed_weeks", lambda season, when=None: 4)
        monkeypatch.setattr(cp, "_final_week", lambda season: 6)
        job = AnalyticsJobStatus(job_type="projections", status="pending")
        db_session.add(job)
        db_session.commit()

        cp.run(db_session, 2025, 5, epochs=1, job=job)

        live = {r.player_id: r.projected_points for r in db_session.query(
            PlayerProjection).filter(PlayerProjection.season == 2025,
                                     PlayerProjection.week == 5)}
        assert live == {"00-0000001": 15.0, "00-0000002": 9.0}
        # Nothing post-kickoff reaches the archive either: week 5 holds only the
        # pre-game row (backfilled, 9.0), while PHI's week 6, not yet started, is
        # archived from this run as usual.
        phi = {v.week: v.projected_points for v in db_session.query(
            PlayerProjectionVintage).filter(
            PlayerProjectionVintage.player_id == "00-0000002",
            PlayerProjectionVintage.as_of_week == 4)}
        assert phi == {5: 9.0, 6: 12.0}

    def test_overwrite_started_rewrites_everything(
            self, db_session, stub_nfl_projections, monkeypatch):
        from database.models import AnalyticsJobStatus
        from scripts import compute_projections as cp

        db_session.add(PlayerProjection(
            season=2025, week=5, player_id="00-0000002", player_name="WR Two",
            position="WR", team="PHI", projected_points=9.0))
        db_session.commit()
        monkeypatch.setattr(cp, "_kicked_off_teams", lambda season, week: {"PHI"})
        monkeypatch.setattr(cp, "_completed_weeks", lambda season, when=None: 4)
        monkeypatch.setattr(cp, "_final_week", lambda season: 5)
        job = AnalyticsJobStatus(job_type="projections", status="pending")
        db_session.add(job)
        db_session.commit()

        cp.run(db_session, 2025, 5, epochs=1, job=job, overwrite_started=True)

        phi = db_session.query(PlayerProjection).filter(
            PlayerProjection.player_id == "00-0000002").one()
        assert phi.projected_points == 12.0

    def test_a_resolvable_submodule_cannot_reach_through_the_stub(
            self, db_session, stub_nfl_projections, monkeypatch):
        """The stub must hold even when the real package is installed.

        `from nfl_projections import ratings` does not stop at the stubbed
        parent: IMPORT_FROM falls back to sys.modules["nfl_projections.ratings"],
        so a submodule another test module left behind is reachable from inside
        `run()`. That is not hypothetical -- importing `nfl_projections.coverage`
        or `.trenches` registers `.ratings` as a side effect, which made three
        tests in this class pass only while the package was MISSING, and only in
        the order that put them first.

        Every layer below is poisoned to a value nothing could mistake for the
        stub. The published mean must still be the stub's own 15.0 and 12.0.
        """
        import sys
        import types

        import pandas as pd

        from database.models import AnalyticsJobStatus
        from scripts import compute_projections as cp

        ratings = types.ModuleType("nfl_projections.ratings")
        ratings.game_environments = lambda season: pd.DataFrame({
            "week": [5, 5, 6, 6], "team": ["DAL", "PHI", "DAL", "PHI"],
            "env_mult": [9.0] * 4})
        roles = types.ModuleType("nfl_projections.roles")
        roles.position_budgets = lambda history: {("DAL", "RB"): 0.0}
        roles.play_weight = lambda pos, rank: 0.0
        roles.apply_team_budget = lambda frame, *a, **k: None
        games = types.ModuleType("nfl_projections.games")
        games.fit_games_model = lambda history, max_season=None: object()
        games.prev_games_map = lambda history, season: {}
        games.expected_games = lambda pos, rank, pg, model: 0.0
        shares = types.ModuleType("nfl_projections.shares")
        shares.project_shares = lambda roster, history, season: pd.DataFrame({
            "player_id": ["00-0000001", "00-0000002"], "team": ["DAL", "PHI"],
            "carry_share": [1.0, 0.0], "target_share": [0.0, 1.0]})
        simulate = types.ModuleType("nfl_projections.simulate")
        simulate.project_distributions = lambda frame, history, **k: (
            pd.DataFrame({"player_id": ["00-0000001", "00-0000002"],
                          "floor": [0.0, 0.0], "median": [0.0, 0.0],
                          "ceiling": [0.0, 0.0]}), None)
        for name, module in (("ratings", ratings), ("roles", roles),
                             ("games", games), ("shares", shares),
                             ("simulate", simulate)):
            monkeypatch.setitem(sys.modules, "nfl_projections." + name, module)

        monkeypatch.setattr(cp, "_completed_weeks", lambda season, when=None: 4)
        monkeypatch.setattr(cp, "_final_week", lambda season: 5)
        job = AnalyticsJobStatus(job_type="projections", status="pending")
        db_session.add(job)
        db_session.commit()

        cp.run(db_session, 2025, 5, epochs=1, job=job)

        live = {r.player_id: r.projected_points for r in db_session.query(
            PlayerProjection).filter(PlayerProjection.season == 2025,
                                     PlayerProjection.week == 5)}
        assert live == {"00-0000001": 15.0, "00-0000002": 12.0}
        arch = {v.player_id: v.projected_points for v in db_session.query(
            PlayerProjectionVintage).filter(
            PlayerProjectionVintage.week == 5,
            PlayerProjectionVintage.as_of_week == 4)}
        assert arch == {"00-0000001": 15.0, "00-0000002": 12.0}


class TestKickedOffTeams:
    @staticmethod
    def _schedule():
        import pandas as pd

        return pd.DataFrame({
            "season": [2026] * 3, "week": [12] * 3, "game_type": ["REG"] * 3,
            "gameday": ["2026-11-25", "2026-11-26", "2026-11-29"],
            "gametime": ["20:00", "16:30", None],
            "home_team": ["LA", "DAL", "KC"], "away_team": ["GB", "NYG", "BUF"],
        })

    def test_wednesday_night_run_after_a_wednesday_game(self):
        from scripts import compute_projections as cp

        # 21:00 Mountain Wednesday = 04:00 UTC Thursday; GB@LA kicked at 20:00 ET.
        got = cp._kicked_off_teams(2026, 12, now="2026-11-26T04:00:00Z",
                                   schedule=self._schedule())
        assert got == {"GB", "LA"}

    def test_before_any_kickoff(self):
        from scripts import compute_projections as cp

        got = cp._kicked_off_teams(2026, 12, now="2026-11-25T12:00:00Z",
                                   schedule=self._schedule())
        assert got == set()

    def test_missing_gametime_counts_from_midnight(self):
        from scripts import compute_projections as cp

        got = cp._kicked_off_teams(2026, 12, now="2026-11-29T06:00:00Z",
                                   schedule=self._schedule())
        assert got == {"GB", "LA", "DAL", "NYG", "KC", "BUF"}


class TestTeamsMissingStats:
    """Scores post within hours; nflverse stats can trail by a day."""

    @staticmethod
    def _schedule():
        import pandas as pd

        return pd.DataFrame({
            "season": [2026] * 3, "week": [1, 1, 1], "game_type": ["REG"] * 3,
            "home_team": ["SEA", "KC", "BUF"], "away_team": ["NE", "DEN", "MIA"],
            # BUF-MIA never got a score: cancelled, or not final yet.
            "home_score": [13.0, 24.0, None],
        })

    def test_flags_scored_games_without_stats(self, monkeypatch):
        import pandas as pd

        from scripts import compute_projections as cp

        monkeypatch.setattr(cp, "_completed_weeks", lambda season, when=None: 1)
        df = pd.DataFrame({"season": [2026, 2026, 2025, 2026],
                           "week": [1, 1, 1, "AVG"],
                           "team": ["SEA", "NE", "KC", "DEN"]})
        week, missing = cp._teams_missing_stats(df, 2026, schedule=self._schedule())
        # KC's only row is last season and DEN's is a season-average row.
        assert (week, missing) == (1, ["DEN", "KC"])

    def test_complete_week_passes(self, monkeypatch):
        import pandas as pd

        from scripts import compute_projections as cp

        monkeypatch.setattr(cp, "_completed_weeks", lambda season, when=None: 1)
        df = pd.DataFrame({"season": [2026] * 4, "week": [1] * 4,
                           "team": ["SEA", "NE", "KC", "DEN"]})
        assert cp._teams_missing_stats(df, 2026, schedule=self._schedule()) == (1, [])

    def test_preseason_is_not_checked(self, monkeypatch):
        import pandas as pd

        from scripts import compute_projections as cp

        monkeypatch.setattr(cp, "_completed_weeks", lambda season, when=None: 0)
        df = pd.DataFrame({"season": [2026], "week": [1], "team": ["SEA"]})
        assert cp._teams_missing_stats(df, 2026, schedule=self._schedule()) == (None, [])


class TestModelCache:
    """Training is ~35 of a run's ~42 minutes, and the model only changes when
    another week is played — so runs inside one week share one."""

    class FakeModel:
        def __init__(self, marker):
            self.marker = marker

        def save(self, directory):
            import os

            os.makedirs(directory, exist_ok=True)
            name = "metadata.json" if directory.endswith("mean") else "q_metadata.json"
            with open(os.path.join(directory, name), "w") as f:
                f.write(self.marker)

    class FakeService:
        def __init__(self, marker="m"):
            outer = TestModelCache
            self.model = outer.FakeModel(marker)
            self.quantile_model = outer.FakeModel(marker)

    def test_round_trip(self, tmp_path):
        from scripts import compute_projections as cp

        key = cp._cache_key(2026, 3, 5, 60)
        cp._save_model(str(tmp_path), key, self.FakeService())
        mean_dir, quantile_dir = cp._cached_model(str(tmp_path), key)
        assert mean_dir and quantile_dir

    def test_another_week_of_football_invalidates_it(self, tmp_path):
        from scripts import compute_projections as cp

        cp._save_model(str(tmp_path), cp._cache_key(2026, 3, 5, 60), self.FakeService())
        assert cp._cached_model(str(tmp_path), cp._cache_key(2026, 4, 5, 60)) == (None, None)
        # ...as does training it differently.
        assert cp._cached_model(str(tmp_path), cp._cache_key(2026, 3, 1, 60)) == (None, None)

    def test_empty_cache_is_a_miss(self, tmp_path):
        from scripts import compute_projections as cp

        assert cp._cached_model(str(tmp_path), cp._cache_key(2026, 3, 5, 60)) == (None, None)

    def test_half_written_cache_is_a_miss(self, tmp_path):
        from scripts import compute_projections as cp

        key = cp._cache_key(2026, 3, 5, 60)
        cp._save_model(str(tmp_path), key, self.FakeService())
        (tmp_path / "quantile" / "q_metadata.json").unlink()
        assert cp._cached_model(str(tmp_path), key) == (None, None)


class TestCompletedWeeks:
    """A week is complete when its last game has been PLAYED.

    Reading `gameday` alone put every game at midnight, so a week with a Monday
    night game counted as complete from that morning: the archive was stamped
    with football that had not happened, and a cached model was thrown away a
    day early (2026-09-28, week 3).
    """

    @staticmethod
    def _schedule():
        import pandas as pd

        return pd.DataFrame({
            "season": [2026] * 5,
            "week": [2, 2, 3, 3, 3],
            "game_type": ["REG"] * 5,
            "gameday": ["2026-09-17", "2026-09-21", "2026-09-24", "2026-09-27", "2026-09-28"],
            "gametime": ["20:15", "20:15", "20:15", "13:00", "20:15"],
        })

    def _weeks(self, when):
        from scripts import compute_projections as cp

        return cp._completed_weeks(2026, when=when, schedule=self._schedule())

    def test_monday_morning_is_not_the_end_of_the_week(self):
        # 10:00 UTC on the day of week 3's Monday nighter: week 2 is done, 3 is not.
        assert self._weeks("2026-09-28T10:00:00Z") == 2

    def test_the_week_closes_after_the_last_game_is_played(self):
        # Kickoff 20:15 ET Monday = 00:15 UTC Tuesday; done a few hours later.
        assert self._weeks("2026-09-29T02:00:00Z") == 2
        assert self._weeks("2026-09-29T05:00:00Z") == 3

    def test_a_thursday_game_does_not_close_its_week(self):
        assert self._weeks("2026-09-25T12:00:00Z") == 2

    def test_before_any_football(self):
        assert self._weeks("2026-09-01T12:00:00Z") == 0


class TestPlayoffWeeks:
    """nflverse numbers the playoffs 19-22; the job projects them like any week."""

    @staticmethod
    def _schedule():
        import pandas as pd

        return pd.DataFrame({
            "season": [2026] * 4, "week": [18, 18, 19, 19],
            "game_type": ["REG", "REG", "WC", "WC"],
            "gameday": ["2027-01-10", "2027-01-10", "2027-01-16", "2027-01-18"],
            "gametime": ["13:00", "20:20", "16:30", "20:15"],
            "home_team": ["DAL", "NYG", "DAL", "KC"],
            "away_team": ["WAS", "PHI", "GB", "BUF"],
            "home_score": [20.0, 17.0, 24.0, 27.0],
        })

    def test_the_wild_card_round_closes_after_monday_night(self):
        from scripts import compute_projections as cp

        def done(when):
            return cp._completed_weeks(2026, when=when, schedule=self._schedule())
        assert done("2027-01-12T12:00:00Z") == 18
        assert done("2027-01-17T12:00:00Z") == 18
        assert done("2027-01-19T06:00:00Z") == 19

    def test_a_playoff_kickoff_locks_its_teams(self):
        from scripts import compute_projections as cp

        assert cp._kicked_off_teams(2026, 19, now="2027-01-17T00:00:00Z",
                                    schedule=self._schedule()) == {"DAL", "GB"}

    def test_missing_playoff_stats_stop_the_run(self, monkeypatch):
        import pandas as pd

        from scripts import compute_projections as cp

        monkeypatch.setattr(cp, "_completed_weeks", lambda season, when=None: 19)
        df = pd.DataFrame({"season": [2026] * 3, "week": [19] * 3,
                           "team": ["DAL", "GB", "KC"]})
        assert cp._teams_missing_stats(df, 2026, schedule=self._schedule()) == (19, ["BUF"])

    def test_only_that_week_is_relabelled(self, monkeypatch):
        from scripts import compute_projections as cp

        monkeypatch.setattr(cp, "_final_week", lambda season: 18)
        monkeypatch.setattr(cp, "_load_schedule", lambda season: self._schedule())
        assert cp._playoff_schedule(2026, 18) == (None, None)
        sched, teams = cp._playoff_schedule(2026, 19)
        assert teams == {"DAL", "GB", "KC", "BUF"}
        assert set(sched[sched.week == 19].game_type) == {"REG"}

    def test_eliminated_teams_are_not_projected(self, db_session, monkeypatch):
        """No bye drops them when the environment table is missing."""
        import sys
        import types

        import pandas as pd

        from database.models import AnalyticsJobStatus
        from scripts import compute_projections as cp

        base = pd.DataFrame([
            {"player_id": "00-0000091", "player_name": "In It", "position": "RB",
             "team": "DAL", "fanduel_fantasy_points": 14.0},
            {"player_id": "00-0000092", "player_name": "Went Home", "position": "RB",
             "team": "NYJ", "fanduel_fantasy_points": 12.0}])
        seen = {}

        class Service:
            last_provenance = {}

            def __init__(self, **kwargs):
                pass

            def project(self, season, week, **kwargs):
                seen.update(kwargs)
                return base.copy()

        pkg = types.ModuleType("nfl_projections")
        pkg.ProjectionService, pkg.__version__, pkg.__path__ = Service, "t", []
        data = types.ModuleType("nfl_projections.dataset")
        data.build_dataset = lambda output_path=None: pd.DataFrame(
            {"season": [2026] * 4, "week": [18] * 4, "team": ["DAL", "WAS", "NYG", "PHI"]})
        pkg.dataset = data
        monkeypatch.setitem(sys.modules, "nfl_projections", pkg)
        monkeypatch.setitem(sys.modules, "nfl_projections.dataset", data)
        monkeypatch.setattr(cp, "_final_week", lambda season: 18)
        monkeypatch.setattr(cp, "_completed_weeks", lambda season, when=None: 18)
        monkeypatch.setattr(cp, "_teams_missing_stats", lambda df, season: (18, []))
        monkeypatch.setattr(cp, "_kicked_off_teams", lambda season, week: set())
        monkeypatch.setattr(cp, "_load_schedule", lambda season: self._schedule())
        monkeypatch.setattr(cp, "_game_environments", lambda season: None)
        monkeypatch.setattr(cp, "_apply_simulator", lambda frame, history, week: None)

        job = AnalyticsJobStatus(job_type="projections", status="pending")
        db_session.add(job)
        db_session.commit()
        cp.run(db_session, 2026, 19, epochs=1, job=job)

        rows = db_session.query(PlayerProjection).filter(
            PlayerProjection.season == 2026, PlayerProjection.week == 19).all()
        assert [r.player_name for r in rows] == ["In It"]
        assert set(seen["schedule"].query("week == 19").game_type) == {"REG"}
