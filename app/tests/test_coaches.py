#!/usr/bin/env python3
"""
Tests for /coaches endpoints.
"""



class TestCoachTendencies:
    def test_unknown_coach_returns_404(self, client):
        """Coach not in schedule DB → 404."""
        response = client.get("/coaches/Unknown%20Coach/tendencies")
        assert response.status_code == 404

    def test_unknown_coach_with_season_returns_404(self, client):
        """Coach not found even with season filter → 404."""
        response = client.get("/coaches/Nobody%20Here/tendencies?season=2024")
        assert response.status_code == 404

    def test_tendencies_url_does_not_crash(self, client):
        """Endpoint is registered and reachable (even if coach not found)."""
        response = client.get("/coaches/Andy%20Reid/tendencies?season=2024")
        # Either 404 (coach not in empty test DB) or 200 with data
        assert response.status_code in (200, 404)


class TestRecordsAcrossSeasons:
    """Every figure comes from the stored schedule, and nowhere else."""

    def _seed(self, db):
        db.add_all([_game(1, "GB", "CHI", 20, 10, season=2023), _game(2, "CHI", "GB", 3, 30, season=2023),
                    _game(1, "GB", "CHI", 10, 20, season=2024)])
        db.flush()

    def test_a_coach_has_each_season_in_order(self, client, db_session):
        self._seed(db_session)
        rows = {c["name"]: c for c in client.get("/coaches/?years=2023&years=2024").json()["data"]}
        assert [(s["season"], s["record"]) for s in rows["Matt LaFleur"]["seasons"]] == [
            (2023, "2-0"), (2024, "0-1")]

    def test_analysis_and_grades(self, client, db_session):
        self._seed(db_session)
        analysis = client.get("/coaches/Matt LaFleur/analysis?years=2023&years=2024").json()
        assert [s["teams"] for s in analysis["seasons"]] == [["GB"], ["GB"]]
        grades = client.get("/coaches/Matt LaFleur/grades?years=2023&years=2024").json()["grades"]
        assert [(g["win_score"], g["win_letter_grade"]) for g in grades] == [(95.0, "A+"), (40.0, "F")]

    def test_compare(self, client, db_session):
        self._seed(db_session)
        body = client.post("/coaches/compare?season=2023", json=["Matt LaFleur", "Ben Johnson"]).json()
        assert body["detailed_data"]["Matt LaFleur"]["overall_record"] == "2-0"
        assert client.post("/coaches/compare?season=2023",
                           json=["Matt LaFleur", "Nobody"]).status_code == 404

    def test_an_unknown_coach_or_season_is_a_404(self, client, db_session):
        self._seed(db_session)
        assert client.get("/coaches/Nobody Here/grades?season=2023").status_code == 404
        for path in ("/coaches/", "/coaches/Matt LaFleur/analysis", "/coaches/Matt LaFleur/grades"):
            assert client.get(f"{path}?season=1950").status_code == 404


class TestCoachesIsActive:
    """DB-path: coaches list includes is_active field, active/legacy split is correct."""

    def _populate(self, db_session):
        from database.models import Schedule
        # 2024 coach — will be active (max season in DB)
        db_session.add(Schedule(
            game_id="2024_01_KC_BAL_ia", season=2024, week=1,
            home_team="KC", away_team="BAL",
            home_score=27, away_score=20,
            home_coach="Andy Reid", away_coach="John Harbaugh",
        ))
        # 2020-only coach — will be legacy
        db_session.add(Schedule(
            game_id="2020_01_HOU_KC_ia", season=2020, week=1,
            home_team="HOU", away_team="KC",
            home_score=20, away_score=34,
            home_coach="Bill O'Brien", away_coach=None,
        ))
        db_session.flush()

    def test_coaches_list_has_is_active_field(self, client, db_session):
        self._populate(db_session)
        body = client.get("/coaches/").json()
        assert body["status"] == "success"
        for coach in body["data"]:
            assert "is_active" in coach

    def test_active_coach_has_is_active_true(self, client, db_session):
        self._populate(db_session)
        body = client.get("/coaches/").json()
        andy = next(c for c in body["data"] if c["name"] == "Andy Reid")
        assert andy["is_active"] is True

    def test_legacy_coach_has_is_active_false(self, client, db_session):
        self._populate(db_session)
        body = client.get("/coaches/").json()
        obrien = next(c for c in body["data"] if c["name"] == "Bill O'Brien")
        assert obrien["is_active"] is False


class TestBreakdownCache:
    """Breakdown endpoint returns from DB cache when CoachSeasonAnalytics is populated."""

    def _setup(self, db_session):
        import json
        from database.models import CoachSeasonAnalytics, Schedule
        db_session.add(Schedule(
            game_id="2024_01_KC_BAL_bc", season=2024, week=1,
            home_team="KC", away_team="BAL",
            home_score=27, away_score=20,
            home_coach="Andy Reid", away_coach="John Harbaugh",
        ))
        blob = {
            "season": 2024, "team": "KC",
            "offense": {
                "total_plays": 60, "pass_rate": 0.6,
                "pass_rate_by_down": {}, "avg_epa_per_play": 0.12,
                "red_zone_pass_rate": None, "fourth_down_attempts": 3,
                "fourth_down_conversion_rate": None, "two_point_attempts": 0,
                "two_point_success_rate": None, "third_down_conversion_rate": 0.45,
                "formation": {"shotgun_rate": 0.6, "no_huddle_rate": 0.05,
                              "play_action_rate": 0.2, "formation_breakdown": {}},
                "personnel": {},
                "run_scheme": {"total_runs": 24, "inside_rate": 0.5,
                               "outside_rate": 0.5, "by_location": {}},
                "passing": {"avg_air_yards": 8.0, "deep_pass_rate": 0.15,
                            "screen_rate": 0.1, "intermediate_rate": 0.4,
                            "scramble_rate": 0.03, "dropback_epa": 0.2,
                            "avg_yac": 5.0, "by_direction": {}},
                "fourth_down_sample": [],
                "third_down_sample": [],
            },
            "defense": {
                "total_plays": 58, "avg_epa_allowed_per_play": -0.05,
                "third_down_stop_rate": 0.6, "red_zone_td_rate_allowed": 0.3,
                "sack_rate": 0.08,
                "scheme": {"blitz_rate": 0.25, "avg_defenders_in_box": 6.5,
                           "blitz_epa_allowed": 0.1, "non_blitz_epa_allowed": -0.1,
                           "qb_hit_rate": 0.12, "sack_rate": 0.08,
                           "personnel_breakdown": {}},
            },
            "strengths": ["Pass-heavy offense"],
            "weaknesses": [],
            "tendencies": ["Shotgun-heavy"],
        }
        db_session.add(CoachSeasonAnalytics(
            coach_name="Andy Reid", season=2024, team="KC",
            breakdown_json=json.dumps(blob),
        ))
        db_session.flush()

    def test_breakdown_returns_200_from_cache(self, client, db_session):
        self._setup(db_session)
        response = client.get("/coaches/Andy%20Reid/breakdown?season=2024")
        assert response.status_code == 200

    def test_breakdown_status_success_from_cache(self, client, db_session):
        self._setup(db_session)
        body = client.get("/coaches/Andy%20Reid/breakdown?season=2024").json()
        assert body["status"] == "success"

    def test_breakdown_data_has_correct_team_and_season(self, client, db_session):
        self._setup(db_session)
        body = client.get("/coaches/Andy%20Reid/breakdown?season=2024").json()
        assert len(body["data"]) == 1
        assert body["data"][0]["team"] == "KC"
        assert body["data"][0]["season"] == 2024

    def test_breakdown_cached_strengths_returned(self, client, db_session):
        self._setup(db_session)
        body = client.get("/coaches/Andy%20Reid/breakdown?season=2024").json()
        assert body["data"][0]["strengths"] == ["Pass-heavy offense"]


def _game(week, home, away, hs, as_, game_type="REG", season=2025):
    from database.models import Schedule
    coaches = {"GB": "Matt LaFleur", "DAL": "Brian Schottenheimer", "CHI": "Ben Johnson"}
    return Schedule(game_id=f"{season}_{week}_{away}_{home}_rec", season=season, week=week,
                    game_type=game_type, home_team=home, away_team=away, home_score=hs,
                    away_score=as_, home_coach=coaches[home], away_coach=coaches[away])


class TestRecordsCountTiesAndSetPlayoffsApart:
    def _seed(self, db):
        db.add_all([_game(1, "GB", "CHI", 20, 10), _game(4, "DAL", "GB", 40, 40),
                    _game(5, "CHI", "GB", 31, 27), _game(19, "CHI", "GB", 31, 27, "WC"),
                    _game(18, "GB", "DAL", None, None)])
        db.flush()

    def test_coach_season(self, client, db_session):
        self._seed(db_session)
        rows = {c["name"]: c for c in client.get("/coaches/?season=2025").json()["data"]}
        season = rows["Matt LaFleur"]["seasons"][0]
        assert season["record"] == "1-1-1" and season["win_percentage"] == 50.0
        assert season["playoff_losses"] == 1 and season["games_coached"] == 3
        assert rows["Matt LaFleur"]["career"]["record"] == "1-1-1"
        assert rows["Ben Johnson"]["seasons"][0]["record"] == "1-1"

    def test_the_grade_still_counts_the_playoffs(self, client, db_session):
        self._seed(db_session)
        grade, = client.get("/coaches/Ben Johnson/grades?season=2025").json()["grades"]
        assert grade["win_score"] == 76.7        # 2 of 3 decided games

    def test_team_records_agree(self, client, db_session):
        self._seed(db_session)
        body = client.get("/teams/records?season=2025").json()
        assert {r["team"]: r["record"] for r in body["data"]} == {
            "GB": "1-1-1", "DAL": "0-0-1", "CHI": "1-1"}

    def test_no_games_is_no_data(self, client):
        assert client.get("/teams/records?season=1950").json()["status"] == "no_data"


def test_a_breakdown_is_final_only_once_its_season_is():
    from datetime import datetime, timedelta
    from types import SimpleNamespace as Row
    from api.coaches import breakdown_is_current
    now = datetime.utcnow()
    old = Row(computed_at=now - timedelta(days=3))
    assert not breakdown_is_current(None, 2020)
    assert breakdown_is_current(old, 2020)
    assert not breakdown_is_current(old, now.year)
    assert breakdown_is_current(Row(computed_at=now), now.year)
