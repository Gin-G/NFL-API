#!/usr/bin/env python3
"""Tests for the FanDuel lineup optimizer endpoint.

The slate CSV is the input because FanDuel's pricing is not fetchable anywhere
free and live — every alternative was dead, historical, licensed or
session-gated. So the endpoint has to be forgiving about what gets uploaded and
honest about what it could not match, which is most of what these pin.
"""

import io
from datetime import datetime

import numpy as np
import pytest

from database.models import (FanduelSlate, LineupBuild, LineupEntry, LineupPlayer,
                             PlayerProjection, Schedule, SlatePlayerRule)

pytest.importorskip("nfl_projections.optimizer",
                    reason="optimizer comes from nfl_projections (installed --no-deps in the image)")


@pytest.fixture(autouse=True)
def _no_lineups_carried_over(_test_engine):
    """Forget every recorded build between tests.

    The engine is session-scoped and the endpoint COMMITS, so builds outlive
    the per-test session's rollback. That was invisible until lineups began
    being deduped against what the week already held: by the tenth test the
    slate had no distinct lineup left and builds came back empty — a true
    answer to a question no test meant to ask.
    """
    from sqlalchemy.orm import sessionmaker

    session = sessionmaker(bind=_test_engine)()
    try:
        for model in (LineupPlayer, LineupEntry, LineupBuild, SlatePlayerRule,
                      FanduelSlate):
            session.query(model).delete()
        session.commit()
    finally:
        session.close()
    yield


@pytest.fixture(autouse=True)
def _no_opportunity_fetch(monkeypatch):
    """The volume context fetches from nflverse. Off by default here so these
    tests stay hermetic and fast; the tests that are ABOUT it inject a frame."""
    from api import optimizer as api_opt

    monkeypatch.setattr(api_opt, "_opportunity", lambda season, week: None)


@pytest.fixture(autouse=True)
def _clean(db_session):
    """The engine is session-scoped and these tests commit, so both tables have
    to be cleared or the second schedule insert collides on its primary key."""
    db_session.query(PlayerProjection).delete()
    db_session.query(Schedule).delete()
    db_session.commit()
    yield


# A FanDuel slate export, trimmed to the columns the optimizer reads. Enough
# bodies to fill QB/2RB/3WR/TE/FLEX/DEF with alternatives at each spot.
#
# "Roster Position" here carries BARE positions — RB, not RB/FLEX — because
# that is what the first real slate upload contained, and matching the
# flex-qualified spelling exactly produced zero lineups with nothing to say why.
# TestBothRosterFormats covers the other spelling.
#
# Salaries are deliberately well under the $60k cap in aggregate. Priced near
# the cap, only one legal lineup fits and any test about lineup DIVERSITY is
# really testing the cap.
SLATE_ROWS = [
    ("Josh Allen", "QB", "QB", 4500, 22.0, "BUF", ""),
    ("Jared Goff", "QB", "QB", 3750, 18.0, "DET", ""),
    ("Bijan Robinson", "RB", "RB", 4250, 18.5, "ATL", ""),
    ("Jahmyr Gibbs", "RB", "RB", 4100, 18.0, "DET", ""),
    ("Derrick Henry", "RB", "RB", 3900, 17.0, "BAL", ""),
    ("Kyren Williams", "RB", "RB", 3250, 13.0, "LA", ""),
    ("Puka Nacua", "WR", "WR", 4000, 17.0, "LA", ""),
    ("Amon-Ra St. Brown", "WR", "WR", 3950, 16.5, "DET", ""),
    ("Ja'Marr Chase", "WR", "WR", 3850, 16.0, "CIN", ""),
    ("Chris Olave", "WR", "WR", 3400, 14.0, "NO", ""),
    ("Davante Adams", "WR", "WR", 3300, 13.5, "LA", ""),
    ("Trey McBride", "TE", "TE", 3000, 13.0, "ARI", ""),
    ("Dallas Goedert", "TE", "TE", 2600, 11.0, "PHI", ""),
    ("Hurt Guy", "WR", "WR", 2000, 9.0, "NYJ", "O"),
    ("Ravens", "D", "D", 2100, 8.5, "BAL", ""),
    ("Broncos", "D", "D", 1950, 8.0, "DEN", ""),
]


def _slate_csv(rows=None):
    rows = rows if rows is not None else SLATE_ROWS
    lines = ["Id,Nickname,Position,Roster Position,Salary,FPPG,Team,Injury Indicator"]
    for i, (name, pos, roster_pos, salary, fppg, team, inj) in enumerate(rows):
        lines.append(f"{i},{name},{pos},{roster_pos},{salary},{fppg},{team},{inj}")
    return io.BytesIO("\n".join(lines).encode())


def _project(db, names_points, season=2026, week=5):
    """Store a published board. Salaries come from the CSV, points from here."""
    for i, (name, points) in enumerate(names_points):
        db.add(PlayerProjection(
            season=season, week=week, player_id=f"00-{i:04d}", player_name=name,
            position="RB", team="DAL", projected_points=points,
            floor=points * 0.4, median=points * 0.95, ceiling=points * 1.8,
            prediction_type="veteran_ml", model_version="1.5.0",
            computed_at=datetime.utcnow()))
    db.commit()


def _board():
    return [(name, fppg + 2) for name, pos, _, _, fppg, _, _ in SLATE_ROWS
            if pos != "D"]


def _post(client, csv=None, **form):
    data = {"season": 2026, "week": 5, **form}
    return client.post("/optimizer/lineups",
                       files={"file": ("slate.csv", csv or _slate_csv(), "text/csv")},
                       data=data)


class TestLineups:
    def test_builds_a_legal_lineup(self, client, db_session):
        _project(db_session, _board())
        body = _post(client, num_lineups=1).json()

        assert body["status"] == "success"
        (lineup,) = body["data"]
        assert len(lineup["players"]) == 9        # QB, 2RB, 3WR, TE, FLEX, DEF
        assert lineup["salary"] <= 60000
        slots = [p["roster_position"] for p in lineup["players"]]
        assert slots.count("QB") == 1 and slots.count("D") == 1

    def test_reports_how_much_of_the_slate_it_matched(self, client, db_session):
        _project(db_session, _board())
        body = _post(client, num_lineups=1).json()
        # Everyone but the two defenses should join to the board.
        assert body["matched_to_projections"] == len(SLATE_ROWS) - 2
        assert body["slate_players"] == len(SLATE_ROWS)

    def test_defenses_fall_back_to_fppg_when_nothing_projects_them(
            self, client, db_session, monkeypatch):
        """Without a defense projection the DEF slot keeps FanDuel's FPPG —
        the behaviour the slot had for its whole life, and still the fallback
        when the projection cannot be had."""
        from api import optimizer as api_optimizer

        monkeypatch.setattr(api_optimizer, "_attach_defense",
                            lambda pool, season, week: pool)
        _project(db_session, _board())
        body = _post(client, num_lineups=1).json()
        defense = next(p for p in body["data"][0]["players"]
                       if p["roster_position"] == "D")
        assert defense["from_model"] is False
        assert defense["projected"] in (8.5, 8.0)

    def test_a_defense_projection_overrides_fppg(self, client, db_session, monkeypatch):
        """And when one exists it wins: FPPG ranks defenses worse than a flat
        league average does, so the slot should not be left on it."""
        from api import optimizer as api_optimizer

        def stub(pool, season, week):
            pool = pool.copy()
            slots = pool["Roster Position"].astype(str).str.upper()
            pool["defense_points"] = np.where(slots.isin(["D", "DEF", "D/ST"]), 11.5, np.nan)
            return pool

        monkeypatch.setattr(api_optimizer, "_attach_defense", stub)
        _project(db_session, _board())
        body = _post(client, num_lineups=1).json()
        defense = next(p for p in body["data"][0]["players"]
                       if p["roster_position"] == "D")
        assert defense["projected"] == 11.5
        assert defense["from_model"] is True

    def test_several_lineups_are_not_one_lineup_repeated(self, client, db_session):
        # 100% exposure: this fixture slate is 16 players, and the default 50%
        # cap means a player may appear in at most half the lineups, which a
        # slate this thin cannot satisfy. A real slate is hundreds deep.
        _project(db_session, _board())
        body = _post(client, num_lineups=3, max_usage_percentage=100).json()
        signatures = {tuple(sorted(p["player_name"] for p in l["players"]))
                      for l in body["data"]}
        assert len(signatures) == len(body["data"]) > 1

    def test_says_so_when_the_exposure_cap_limits_the_count(self, client, db_session):
        _project(db_session, _board())
        body = _post(client, num_lineups=3, max_usage_percentage=50).json()
        assert body["requested"] == 3
        assert body["count"] < 3
        assert "exposure cap" in body["note"]

    def test_no_note_when_it_delivered_what_was_asked(self, client, db_session):
        _project(db_session, _board())
        assert _post(client, num_lineups=1).json()["note"] is None

    def test_injured_players_are_dropped(self, client, db_session):
        _project(db_session, _board())
        body = _post(client, num_lineups=3).json()
        names = {p["player_name"] for l in body["data"] for p in l["players"]}
        assert "Hurt Guy" not in names        # Injury Indicator "O"

    def test_exclusions_are_honoured(self, client, db_session):
        _project(db_session, _board())
        body = _post(client, num_lineups=2, exclude="Josh Allen").json()
        names = {p["player_name"] for l in body["data"] for p in l["players"]}
        assert "Josh Allen" not in names
        assert "Jared Goff" in names

    def test_ceiling_objective_is_accepted(self, client, db_session):
        _project(db_session, _board())
        assert _post(client, num_lineups=1, objective="ceiling").json()["objective"] == (
            "ceiling")


class TestBadInput:
    def test_a_csv_that_is_not_a_slate_export(self, client, db_session):
        _project(db_session, _board())
        resp = _post(client, csv=io.BytesIO(b"name,points\nSomebody,12\n"))
        assert resp.status_code == 400
        assert "Nickname" in resp.json()["detail"]

    def test_an_empty_file(self, client, db_session):
        _project(db_session, _board())
        assert _post(client, csv=io.BytesIO(b"")).status_code == 400

    def test_a_week_with_no_projections(self, client, db_session):
        _project(db_session, _board(), week=5)
        resp = _post(client, week=9)
        assert resp.status_code == 404
        assert "week 9" in resp.json()["detail"]

    def test_constraints_nothing_can_satisfy(self, client, db_session):
        """And it says by how much.

        The old message named the cap and the exclusions and left the user to
        work out which — on a slate where a lineup plainly fitted and the
        greedy builder simply could not find it. The solve is exact now, so
        this fires only when nothing really fits, and it reports the number
        that makes it actionable.
        """
        _project(db_session, _board())
        resp = _post(client, num_lineups=1, salary_cap=1000)
        assert resp.status_code == 422
        detail = resp.json()["detail"]
        assert "$1,000" in detail           # the cap they asked for
        # The shortfall comes from the package, which the image installs from a
        # branch -- so an older one degrades to an honest generic message
        # rather than breaking the response. Both are correct; assert whichever
        # this configuration can actually produce.
        from nfl_projections import optimizer as opt

        if hasattr(opt, "cheapest_lineup_cost"):
            assert "cheapest legal lineup" in detail
            assert "$27,150" in detail      # the real number, not a guess
        else:
            # Without it the message still names the cap; it just cannot say
            # by how much.
            assert "exposure cap" in detail

    def test_absurd_lineup_counts_are_refused(self, client, db_session):
        _project(db_session, _board())
        assert _post(client, num_lineups=500).status_code == 400


class TestSlateCoverage:
    def test_describes_the_board_before_any_upload(self, client, db_session):
        _project(db_session, [("A", 10.0), ("B", 12.0)])
        body = client.get("/optimizer/slate-coverage?season=2026&week=5").json()
        assert body["projected_players"] == 2
        assert body["by_position"] == {"RB": 2}
        assert "DEF is not projected" in body["note"]

    def test_no_projections_says_so(self, client):
        assert client.get("/optimizer/slate-coverage?season=2026&week=5").json()["status"] == (
            "no_data")


class TestBothRosterFormats:
    """Either spelling of Roster Position has to work — the export has used both."""

    def test_flex_qualified_spelling_also_builds(self, client, db_session):
        rows = [(name, pos,
                 {"RB": "RB/FLEX", "WR": "WR/FLEX", "TE": "TE/FLEX", "D": "DEF"}.get(pos, pos),
                 salary, fppg, team, inj)
                for name, pos, _, salary, fppg, team, inj in SLATE_ROWS]
        _project(db_session, _board())
        body = _post(client, csv=_slate_csv(rows), num_lineups=1).json()
        assert len(body["data"][0]["players"]) == 9

    def test_an_unrecognised_format_says_which_slots_are_empty(self, client, db_session):
        # Garbage in the roster column: every slot is 0 eligible, and the error
        # should say so rather than blame the salary cap.
        rows = [(name, "ZZ", "ZZ", salary, fppg, team, inj)
                for name, _, _, salary, fppg, team, inj in SLATE_ROWS]
        _project(db_session, _board())
        resp = _post(client, csv=_slate_csv(rows), num_lineups=1)
        assert resp.status_code == 422
        detail = resp.json()["detail"]
        assert "QB (0 eligible)" in detail
        assert "format we do not recognise" in detail


class TestSlates:
    """The export is always the whole Thursday-Monday list; the contest may not be."""

    @staticmethod
    def _schedule(db):
        from database.models import Schedule

        games = [
            ("2026_05_SEA_DEN", "2026-10-15", "20:15", "SEA", "DEN"),    # Thursday
            ("2026_05_HOU_JAX", "2026-10-18", "09:30", "HOU", "JAX"),    # London
            ("2026_05_CHI_ATL", "2026-10-18", "13:00", "CHI", "ATL"),    # main
            ("2026_05_BUF_LV", "2026-10-18", "16:25", "BUF", "LV"),      # main
            ("2026_05_DAL_GB", "2026-10-18", "20:20", "DAL", "GB"),      # Sunday night
            ("2026_05_WAS_SF", "2026-10-19", "20:15", "WAS", "SF"),      # Monday
        ]
        for gid, day, time, away, home in games:
            db.add(Schedule(game_id=gid, season=2026, week=5, game_type="REG",
                            gameday=day, gametime=time, away_team=away, home_team=home))
        db.commit()

    def _teams(self, db, slate):
        from api.optimizer import _slate_teams

        self._schedule(db)
        teams, games = _slate_teams(db, 2026, 5, slate)
        return teams, games

    def test_main_is_the_one_and_four_oclock_windows(self, db_session):
        teams, games = self._teams(db_session, "main")
        assert teams == {"CHI", "ATL", "BUF", "LV"}
        assert len(games) == 2        # no London, no Sunday night, no Thu/Mon

    def test_sunday_includes_london_and_sunday_night(self, db_session):
        teams, _ = self._teams(db_session, "sunday")
        assert teams == {"HOU", "JAX", "CHI", "ATL", "BUF", "LV", "DAL", "GB"}

    def test_primetime_is_thursday_sunday_night_and_monday(self, db_session):
        teams, _ = self._teams(db_session, "primetime")
        assert teams == {"SEA", "DEN", "DAL", "GB", "WAS", "SF"}

    def test_all_means_no_filtering(self, db_session):
        teams, games = self._teams(db_session, "all")
        assert teams is None and games == []

    def test_filtering_drops_the_other_games_players(self, client, db_session):
        self._schedule(db_session)
        _project(db_session, _board())
        # Fixture teams are BUF/DET/ATL/BAL/LA/CIN/NO/ARI/PHI/NYJ/DEN — of those,
        # only ATL and BUF are in the main slate, so a lineup cannot be filled.
        resp = _post(client, num_lineups=1, slate="main")
        assert resp.status_code == 422

    def test_fanduel_team_codes_are_not_dropped_from_a_slate(self, client, db_session):
        # FanDuel writes JAC/LAR/WSH; the schedule writes JAX/LA/WAS. Compared
        # raw, the 2026 wk12 main slate silently lost every Jaguar.
        from database.models import Schedule

        codes = {"BUF": "BUF", "DET": "DET", "ATL": "ATL", "BAL": "JAC", "LA": "LAR",
                 "CIN": "CIN", "NO": "NO", "ARI": "WSH", "PHI": "PHI", "NYJ": "NYJ",
                 "DEN": "DEN"}
        rows = [(n, p, rp, s, f, codes[t], i) for n, p, rp, s, f, t, i in SLATE_ROWS]
        sched = sorted({"JAX" if c == "JAC" else "LA" if c == "LAR" else
                        "WAS" if c == "WSH" else c for c in codes.values()})
        for k in range(0, len(sched), 2):
            away, home = sched[k], sched[(k + 1) % len(sched)]
            db_session.add(Schedule(game_id=f"2026_05_{away}_{home}_{k}", season=2026,
                                    week=5, game_type="REG", gameday="2026-10-18",
                                    gametime="13:00", away_team=away, home_team=home))
        db_session.commit()
        _project(db_session, _board())
        body = _post(client, csv=_slate_csv(rows), num_lineups=1, slate="main").json()
        assert body["slate_players"] == len(SLATE_ROWS)

    def test_the_response_names_the_games(self, client, db_session):
        self._schedule(db_session)
        _project(db_session, _board())
        body = _post(client, num_lineups=1, slate="all").json()
        assert body["slate"] == "all"
        assert body["players_in_file"] == len(SLATE_ROWS)


class TestShowdownRouting:
    """A Showdown export is detected and routed, not forced through classic rules."""

    @staticmethod
    def _showdown_csv():
        rows = [
            ("CeeDee Lamb", "WR", 12600, 18900, 25.7),
            ("Dak Prescott", "QB", 11800, 17700, 21.3),
            ("Bucky Irving", "RB", 11200, 16800, 10.2),
            ("Mike Evans", "WR", 9800, 14700, 14.1),
            ("Jake Ferguson", "TE", 7600, 11400, 9.4),
            ("Cheap Flyer", "WR", 4500, 6750, 5.0),
            ("Deep Guy", "TE", 3500, 5250, 3.0),
            ("Dallas Cowboys", "D", 4200, 6300, 7.5),
        ]
        lines = ["Id,Position,Nickname,FPPG,Salary,MVP 1.5x Salary,Game,Team,"
                 "Opponent,Injury Indicator,Roster Position"]
        for i, (name, pos, salary, mvp_salary, fppg) in enumerate(rows):
            lines.append(f"{i},{pos},{name},{fppg},{salary},{mvp_salary},TB@DAL,DAL,TB,,"
                         f"MVP - 1.5X Points/AnyFLEX")
        return io.BytesIO("\n".join(lines).encode())

    def _board(self, db):
        _project(db, [("CeeDee Lamb", 18.0), ("Dak Prescott", 19.0),
                      ("Bucky Irving", 12.0), ("Mike Evans", 13.0),
                      ("Jake Ferguson", 9.0), ("Cheap Flyer", 6.0), ("Deep Guy", 4.0)])

    def test_it_builds_a_five_player_lineup(self, client, db_session):
        self._board(db_session)
        body = _post(client, csv=self._showdown_csv(), num_lineups=1).json()
        assert body["contest"] == "showdown"
        assert body["slate"] == "single_game"
        (lineup,) = body["data"]
        assert len(lineup["players"]) == 5
        assert lineup["players"][0]["roster_position"] == "MVP"
        assert lineup["salary"] <= 60000

    def test_the_slate_filter_is_ignored_for_one_game(self, client, db_session):
        # "main" would drop every team if applied; a Showdown file has one game.
        self._board(db_session)
        body = _post(client, csv=self._showdown_csv(), num_lineups=1, slate="main").json()
        assert body["contest"] == "showdown"
        assert body["games"] == []

    def test_an_impossible_cap_explains_mvp_pricing(self, client, db_session):
        self._board(db_session)
        resp = _post(client, csv=self._showdown_csv(), num_lineups=1, salary_cap=5000)
        assert resp.status_code == 422
        assert "MVP pricing" in resp.json()["detail"]

    def test_a_classic_file_still_goes_through_classic(self, client, db_session):
        _project(db_session, _board())
        assert _post(client, num_lineups=1).json()["contest"] == "classic"

    def test_one_kicker_by_default(self, client, db_session):
        self._board(db_session)
        body = _post(client, csv=self._showdown_csv(), num_lineups=1).json()
        assert body["position_limits"] == {"K": 1, "D": 1}

    def test_the_limit_can_be_turned_off(self, client, db_session):
        self._board(db_session)
        body = _post(client, csv=self._showdown_csv(), num_lineups=1,
                     one_kicker=False).json()
        assert body["position_limits"] is None

    def test_classic_is_unaffected_by_it(self, client, db_session):
        _project(db_session, _board())
        assert _post(client, num_lineups=1).json()["position_limits"] is None


class TestOpportunityContext:
    """Volume rides along beside the lineup and never inside it.

    `EXPERIMENTS.md`, "Opportunity share: the premise is right, the board
    already has it": opportunity per game correlates 0.974 with itself across
    odd and even weeks and touchdowns per opportunity manage 0.178, so the
    reasoning behind the request is sound. But the board carries volume as input
    features already, and held out of its own season the one residual term buys
    0.2 points of top-24 overlap in 4 weeks of 83. So it is shown, not scored.
    """

    @staticmethod
    def _context(names):
        import pandas as pd

        return pd.DataFrame({
            "player_id": [f"00-{i:08d}" for i in range(len(names))],
            "opp_per_game": [12.0] * len(names),
            "opp_share": [0.22] * len(names),
            "xfp_per_game": [15.0] * len(names),
            "volume_td_gap": [4.0] * len(names),
            "share_jump": [0.05] * len(names),
            "prior_games": [5] * len(names),
        })

    def test_the_response_carries_the_volume_columns(self, client, db_session,
                                                     monkeypatch):
        from api import optimizer as api_opt

        _project(db_session, _board())
        rows = db_session.query(PlayerProjection).all()
        ctx = self._context([r.player_name for r in rows])
        ctx["player_id"] = [r.player_id for r in rows]
        monkeypatch.setattr(api_opt, "_opportunity", lambda season, week: ctx)

        body = _post(client).json()
        assert body["status"] == "success"
        assert body["opportunity_is_context_only"] is True
        player = body["data"][0]["players"][0]
        assert player["opportunities"] == pytest.approx(12.0)
        assert player["opportunity_share"] == pytest.approx(0.22)
        assert player["volume_td_gap"] == pytest.approx(4.0)

    def test_an_unreachable_context_does_not_fail_the_build(self, client,
                                                            db_session, monkeypatch):
        """nflverse being slow must not cost somebody their lineups."""
        from api import optimizer as api_opt

        def boom(season, week):
            raise RuntimeError("nflverse timeout")

        monkeypatch.setattr(api_opt, "_opportunity", boom)
        _project(db_session, _board())
        body = _post(client).json()
        assert body["status"] == "success"
        assert body["data"]

    def test_volume_does_not_change_which_players_are_picked(self, client,
                                                             db_session, monkeypatch):
        """The measured decision, end to end: identical lineups either way."""
        from api import optimizer as api_opt

        _project(db_session, _board())
        rows = db_session.query(PlayerProjection).all()
        # A context that would wreck the board if it ever reached the objective:
        # every number inverted against the projection.
        import pandas as pd

        ctx = pd.DataFrame({
            "player_id": [r.player_id for r in rows],
            "opp_per_game": [99.0 - (r.projected_points or 0) for r in rows],
            "opp_share": [0.9] * len(rows),
            "xfp_per_game": [99.0] * len(rows),
            "volume_td_gap": [50.0] * len(rows),
            "share_jump": [0.5] * len(rows),
            "prior_games": [5] * len(rows),
        })
        # dedupe off: the point is that two builds of the SAME pool agree, and
        # a deduped second build would differ for a reason that is not volume.
        without = _post(client, dedupe=False).json()
        monkeypatch.setattr(api_opt, "_opportunity", lambda season, week: ctx)
        withctx = _post(client, dedupe=False).json()
        for a, b in zip(without["data"], withctx["data"]):
            assert [p["player_name"] for p in a["players"]] \
                == [p["player_name"] for p in b["players"]]
            assert a["projected"] == pytest.approx(b["projected"])


class TestFanduelUploadDownload:
    """GET /optimizer/builds/{id}/upload.csv — the file FanDuel bulk entry takes."""

    def test_a_build_comes_back_as_a_csv_attachment(self, client, db_session):
        _project(db_session, _board())
        build_id = _post(client, num_lineups=2).json()["build_id"]

        response = client.get(f"/optimizer/builds/{build_id}/upload.csv")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/csv")
        assert "attachment" in response.headers["content-disposition"]
        assert f"build{build_id}" in response.headers["content-disposition"]

    def test_the_csv_is_nine_columns_in_fanduels_order(self, client, db_session):
        _project(db_session, _board())
        body = _post(client, num_lineups=2).json()
        build_id = body["build_id"]

        lines = client.get(
            f"/optimizer/builds/{build_id}/upload.csv").text.strip().split("\r\n")
        assert lines[0] == "QB,RB,RB,WR,WR,WR,TE,FLEX,DEF"
        # However many fit this thin fixture slate — one row each, and no
        # header counted twice.
        assert len(lines) == len(body["data"]) + 1
        assert all(len(line.split(",")) == 9 for line in lines[1:])

    def test_cells_carry_the_fanduel_id(self, client, db_session):
        _project(db_session, _board())
        build_id = _post(client, num_lineups=1).json()["build_id"]

        row = client.get(
            f"/optimizer/builds/{build_id}/upload.csv").text.strip().split("\r\n")[1]
        # The fixture CSV ids are plain integers; what matters is that the id
        # from the slate file is what gets written, not the player's name alone.
        assert all(":" in cell for cell in row.split(","))

    def test_the_contest_id_can_be_rewritten(self, client, db_session):
        _project(db_session, _board())
        build_id = _post(client, num_lineups=1).json()["build_id"]

        row = client.get(f"/optimizer/builds/{build_id}/upload.csv",
                         params={"contest_id": "135859"}).text.strip().split("\r\n")[1]
        assert all(cell.startswith("135859-") for cell in row.split(","))

    def test_bare_ids_can_be_asked_for(self, client, db_session):
        _project(db_session, _board())
        build_id = _post(client, num_lineups=1).json()["build_id"]

        row = client.get(f"/optimizer/builds/{build_id}/upload.csv",
                         params={"include_names": "false"}).text.strip().split("\r\n")[1]
        assert not any(":" in cell for cell in row.split(","))

    def test_an_unknown_build_is_a_404(self, client, db_session):
        assert client.get("/optimizer/builds/999999/upload.csv").status_code == 404

    def test_a_build_without_stored_ids_explains_itself(self, client, db_session):
        _project(db_session, _board())
        build_id = _post(client, num_lineups=1).json()["build_id"]
        for player in db_session.query(LineupPlayer).all():
            player.fanduel_id = None
        db_session.commit()

        response = client.get(f"/optimizer/builds/{build_id}/upload.csv")
        assert response.status_code == 409
        assert "Rebuild" in response.json()["detail"]


class TestContestPresets:
    """POST /optimizer/lineups with contest_type + aggression."""

    def test_cash_builds(self, client, db_session):
        _project(db_session, _board())
        body = _post(client, contest_type="cash", aggression=100).json()
        assert body["status"] == "success"
        assert body["data"]

    def test_gpp_builds(self, client, db_session):
        _project(db_session, _board())
        body = _post(client, contest_type="gpp", aggression=0).json()
        assert body["status"] == "success"
        assert body["data"]

    def test_cash_at_full_aggression_commits_to_one_lineup(self, client, db_session):
        # The dial's whole point: at 100 it plays the board's best lineup
        # rather than hedging across several near-copies.
        _project(db_session, _board())
        loud = _post(client, contest_type="cash", aggression=100).json()
        quiet = _post(client, contest_type="cash", aggression=0).json()
        assert len(loud["data"]) <= len(quiet["data"])

    def test_the_preset_overrides_the_plain_defaults(self, client, db_session):
        _project(db_session, _board())
        body = _post(client, contest_type="gpp", aggression=100).json()
        # gpp runs the ceiling objective, which the bare default does not.
        assert body.get("objective") == "ceiling", body

    def test_an_unknown_contest_type_is_a_400(self, client, db_session):
        _project(db_session, _board())
        assert _post(client, contest_type="showdown").status_code == 400

    def test_no_contest_type_leaves_behaviour_alone(self, client, db_session):
        _project(db_session, _board())
        body = _post(client, num_lineups=1).json()
        assert body["objective"] == "mean"


class TestThePlayerPoolTable:
    """GET /optimizer/pool — the uploaded CSV as a table you can act on.

    The global exposure cap applies to everyone equally and can neither require
    a player nor name one, so wanting a particular back left nothing to type.
    """

    @staticmethod
    def _upload(client, db_session):
        _project(db_session, _board())
        assert _post(client, num_lineups=1).json()["status"] == "success"

    def test_it_shows_every_player_in_the_file(self, client, db_session):
        self._upload(client, db_session)
        body = client.get("/optimizer/pool", params={"season": 2026, "week": 5}).json()
        assert body["status"] == "success"
        assert body["players_in_file"] == len(SLATE_ROWS)
        assert {r["nickname"] for r in body["data"]} == {r[0] for r in SLATE_ROWS}

    def test_a_row_carries_the_price_the_board_and_the_value(self, client, db_session):
        self._upload(client, db_session)
        body = client.get("/optimizer/pool", params={"season": 2026, "week": 5}).json()
        row = next(r for r in body["data"] if r["nickname"] == "Jahmyr Gibbs")
        assert row["salary"] == 4100
        assert row["projected_points"] == pytest.approx(20.0)
        assert row["value"] == pytest.approx(20.0 / 4.1, abs=1e-2)
        assert row["team"] == "DET"

    def test_an_out_player_is_shown_but_marked_unrosterable(self, client, db_session):
        """Shown, not hidden: the reason he is missing from lineups is the
        point of having a table."""
        self._upload(client, db_session)
        body = client.get("/optimizer/pool", params={"season": 2026, "week": 5}).json()
        row = next(r for r in body["data"] if r["nickname"] == "Hurt Guy")
        assert row["injury_flag"] == "O"
        assert row["rosterable"] is False

    def test_a_healthy_player_carries_no_flag_at_all(self, client, db_session):
        """An empty injury cell is a float NaN out of read_csv, and NaN is
        truthy -- so `str(value or "")` yielded the string "NAN" and every
        healthy player on the slate was reported as carrying a flag."""
        self._upload(client, db_session)
        body = client.get("/optimizer/pool", params={"season": 2026, "week": 5}).json()
        healthy = [r for r in body["data"] if r["nickname"] != "Hurt Guy"]
        assert healthy
        assert all(r["injury_flag"] is None for r in healthy)
        assert all(r["rosterable"] for r in healthy)

    def test_a_defense_says_it_is_not_from_the_model(self, client, db_session):
        self._upload(client, db_session)
        body = client.get("/optimizer/pool", params={"season": 2026, "week": 5}).json()
        row = next(r for r in body["data"] if r["nickname"] == "Ravens")
        assert row["from_model"] is False
        assert row["fppg"] == pytest.approx(8.5)

    def test_it_shows_what_the_week_already_holds(self, client, db_session):
        self._upload(client, db_session)
        body = client.get("/optimizer/pool", params={"season": 2026, "week": 5}).json()
        assert body["lineups_entered"] == 1
        used = [r for r in body["data"] if r["entered_lineups"]]
        assert len(used) == 9
        assert all(r["entered_exposure"] == 100.0 for r in used)

    def test_it_can_be_filtered(self, client, db_session):
        self._upload(client, db_session)
        body = client.get("/optimizer/pool",
                          params={"season": 2026, "week": 5, "position": "RB"}).json()
        assert {r["position"] for r in body["data"]} == {"RB"}
        body = client.get("/optimizer/pool",
                          params={"season": 2026, "week": 5, "search": "gibbs"}).json()
        assert [r["nickname"] for r in body["data"]] == ["Jahmyr Gibbs"]

    def test_with_no_slate_it_says_the_upload_is_what_is_missing(self, client,
                                                                db_session):
        body = client.get("/optimizer/pool", params={"season": 2026, "week": 5})
        assert body.status_code == 404
        assert "cannot be derived" in body.json()["detail"]


class TestSettingAPoolRule:
    @staticmethod
    def _upload(client, db_session):
        _project(db_session, _board())
        assert _post(client, num_lineups=1).json()["status"] == "success"

    @staticmethod
    def _set(client, rules):
        return client.post("/optimizer/pool",
                           params={"season": 2026, "week": 5}, json=rules)

    def test_a_rule_is_stored_and_read_back(self, client, db_session):
        self._upload(client, db_session)
        body = self._set(client, [{"nickname": "Jahmyr Gibbs", "rule": "lock"}]).json()
        assert body["status"] == "success"
        assert body["rules"]["Jahmyr Gibbs"]["kind"] == "lock"

        pool = client.get("/optimizer/pool",
                          params={"season": 2026, "week": 5}).json()
        row = next(r for r in pool["data"] if r["nickname"] == "Jahmyr Gibbs")
        assert row["rule"]["min_exposure"] == 100.0

    @pytest.mark.parametrize("rule,kind", [
        ("lock", "lock"), ("exclude", "exclude"), ("40", "target")])
    def test_the_three_shapes_a_rule_takes(self, client, db_session, rule, kind):
        self._upload(client, db_session)
        body = self._set(client, [{"nickname": "Puka Nacua", "rule": rule}]).json()
        assert body["rules"]["Puka Nacua"]["kind"] == kind

    def test_a_cap_without_a_floor_is_stored_as_one(self, client, db_session):
        self._upload(client, db_session)
        body = self._set(client, [{"nickname": "Puka Nacua",
                                   "max_exposure": 30}]).json()
        assert body["rules"]["Puka Nacua"] == {
            "min_exposure": None, "max_exposure": 30.0, "kind": "cap",
            "note": None, "updated_at": body["rules"]["Puka Nacua"]["updated_at"]}

    def test_a_note_rides_along(self, client, db_session):
        self._upload(client, db_session)
        body = self._set(client, [{"nickname": "Puka Nacua", "rule": "lock",
                                   "note": "starter confirmed"}]).json()
        assert body["rules"]["Puka Nacua"]["note"] == "starter confirmed"

    def test_a_misspelled_name_is_refused(self, client, db_session):
        self._upload(client, db_session)
        response = self._set(client, [{"nickname": "Puka Nakua", "rule": "lock"}])
        assert response.status_code == 422
        assert "not on slate" in response.json()["detail"]

    def test_requiring_a_player_the_slate_says_is_out_is_refused(self, client,
                                                                 db_session):
        self._upload(client, db_session)
        response = self._set(client, [{"nickname": "Hurt Guy", "rule": "lock"}])
        assert response.status_code == 422
        assert "marked O" in response.json()["detail"]

    def test_excluding_an_out_player_is_fine(self, client, db_session):
        """A fade is never contradicted by the injury report."""
        self._upload(client, db_session)
        assert self._set(client, [{"nickname": "Hurt Guy",
                                   "rule": "exclude"}]).status_code == 200

    def test_a_floor_above_its_ceiling_is_refused(self, client, db_session):
        self._upload(client, db_session)
        response = self._set(client, [{"nickname": "Puka Nacua",
                                       "min_exposure": 80, "max_exposure": 20}])
        assert response.status_code == 400
        assert "above its" in response.json()["detail"]

    def test_a_percentage_over_100_is_refused(self, client, db_session):
        self._upload(client, db_session)
        assert self._set(client, [{"nickname": "Puka Nacua",
                                   "max_exposure": 140}]).status_code == 400

    def test_nulls_clear_a_rule(self, client, db_session):
        self._upload(client, db_session)
        self._set(client, [{"nickname": "Puka Nacua", "rule": "lock"}])
        body = self._set(client, [{"nickname": "Puka Nacua",
                                   "min_exposure": None,
                                   "max_exposure": None}]).json()
        assert body["cleared"] == ["Puka Nacua"]
        assert body["rules"] == {}

    def test_the_whole_pool_can_be_cleared(self, client, db_session):
        self._upload(client, db_session)
        self._set(client, [{"nickname": "Puka Nacua", "rule": "lock"},
                           {"nickname": "Chris Olave", "rule": "exclude"}])
        body = client.delete("/optimizer/pool",
                             params={"season": 2026, "week": 5}).json()
        assert body["cleared"] == 2
        pool = client.get("/optimizer/pool",
                          params={"season": 2026, "week": 5}).json()
        assert pool["rules_set"] == 0


class TestASavedRuleSteersEveryBuild:
    """The point of storing it: say it once, not on every request."""

    @staticmethod
    def _upload(client, db_session):
        _project(db_session, _board())
        assert _post(client, num_lineups=1).json()["status"] == "success"

    def test_a_locked_player_turns_up_in_every_lineup(self, client, db_session):
        self._upload(client, db_session)
        # Kyren Williams is the cheapest, worst back the board rates: without a
        # rule he is in no lineup at all.
        before = _post(client, num_lineups=3, max_usage_percentage=100,
                       dedupe=False).json()
        assert not any(p["player_name"] == "Kyren Williams"
                       for l in before["data"] for p in l["players"])

        client.post("/optimizer/pool", params={"season": 2026, "week": 5},
                    json=[{"nickname": "Kyren Williams", "rule": "lock"}])
        after = _post(client, num_lineups=3, max_usage_percentage=100,
                      dedupe=False).json()
        assert all(any(p["player_name"] == "Kyren Williams" for p in l["players"])
                   for l in after["data"])
        assert after["player_rules"]["Kyren Williams"] == {"min": 100.0,
                                                           "max": 100.0}

    def test_an_excluded_player_turns_up_in_none(self, client, db_session):
        self._upload(client, db_session)
        client.post("/optimizer/pool", params={"season": 2026, "week": 5},
                    json=[{"nickname": "Bijan Robinson", "rule": "exclude"}])
        body = _post(client, num_lineups=3, max_usage_percentage=100,
                     dedupe=False).json()
        assert not any(p["player_name"] == "Bijan Robinson"
                       for l in body["data"] for p in l["players"])

    def test_a_percentage_is_delivered(self, client, db_session):
        self._upload(client, db_session)
        client.post("/optimizer/pool", params={"season": 2026, "week": 5},
                    json=[{"nickname": "Kyren Williams", "min_exposure": 50,
                           "max_exposure": 50}])
        body = _post(client, num_lineups=4, max_usage_percentage=100,
                     dedupe=False).json()
        used = sum(1 for l in body["data"]
                   if any(p["player_name"] == "Kyren Williams"
                          for p in l["players"]))
        assert used == 2

    def test_the_saved_pool_can_be_ignored_for_one_build(self, client, db_session):
        self._upload(client, db_session)
        client.post("/optimizer/pool", params={"season": 2026, "week": 5},
                    json=[{"nickname": "Kyren Williams", "rule": "lock"}])
        body = _post(client, num_lineups=2, max_usage_percentage=100,
                     dedupe=False, use_saved_rules=False).json()
        assert body["player_rules"] == {}

    def test_the_request_wins_over_the_saved_rule(self, client, db_session):
        self._upload(client, db_session)
        client.post("/optimizer/pool", params={"season": 2026, "week": 5},
                    json=[{"nickname": "Kyren Williams", "rule": "lock"}])
        body = _post(client, num_lineups=2, max_usage_percentage=100,
                     dedupe=False, pool="Kyren Williams:exclude").json()
        assert not any(p["player_name"] == "Kyren Williams"
                       for l in body["data"] for p in l["players"])

    def test_a_lock_in_the_request_alone_also_works(self, client, db_session):
        self._upload(client, db_session)
        body = _post(client, num_lineups=2, max_usage_percentage=100,
                     dedupe=False, lock="Kyren Williams").json()
        assert all(any(p["player_name"] == "Kyren Williams" for p in l["players"])
                   for l in body["data"])

    def test_a_misspelled_lock_refuses_the_build(self, client, db_session):
        """Rather than quietly building without him."""
        self._upload(client, db_session)
        response = _post(client, num_lineups=1, lock="Kenneth Walker III")
        assert response.status_code == 422
        assert "not on this slate" in response.json()["detail"]

    def test_an_unparseable_pool_spec_says_how_to_write_one(self, client,
                                                            db_session):
        self._upload(client, db_session)
        response = _post(client, num_lineups=1, pool="Kyren Williams")
        assert response.status_code == 400
        assert "Name:lock" in response.json()["detail"]

    def test_impossible_locks_are_refused_with_the_reason(self, client, db_session):
        self._upload(client, db_session)
        response = _post(client, num_lineups=1, lock="Josh Allen,Jared Goff")
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert "no legal lineup" in detail or "contradictory" in detail
