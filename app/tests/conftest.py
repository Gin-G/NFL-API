#!/usr/bin/env python3
"""
Shared test fixtures and configuration.
"""

import sys
import os
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

# Ensure app directory is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Writes need the admin token (auth.py); the shared client below sends this one.
os.environ["ADMIN_TOKEN"] = "test-admin-token"


# ---------------------------------------------------------------------------
# In-memory SQLite DB for tests
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def _test_engine():
    """Session-scoped SQLite in-memory engine with all tables created."""
    from database.models import Base
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return engine


@pytest.fixture
def db_session(_test_engine):
    """Per-test DB session. Rolls back after each test."""
    Session = sessionmaker(bind=_test_engine)
    session = Session()
    yield session
    session.rollback()
    session.close()


# ---------------------------------------------------------------------------
# Sample DataFrames
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_teams_df():
    return pd.DataFrame([
        {
            "team_abbr": "KC", "team_name": "Kansas City Chiefs",
            "team_conf": "AFC", "team_division": "AFC West",
            "team_color": "#E31837", "team_color2": "#FFB81C",
        },
        {
            "team_abbr": "SF", "team_name": "San Francisco 49ers",
            "team_conf": "NFC", "team_division": "NFC West",
            "team_color": "#AA0000", "team_color2": "#B3995D",
        },
    ])


@pytest.fixture
def sample_schedules_df():
    return pd.DataFrame([
        {
            "season": 2023, "week": 1,
            "home_team": "KC", "away_team": "DET",
            "home_score": 21, "away_score": 20,
        },
        {
            "season": 2023, "week": 1,
            "home_team": "SF", "away_team": "PIT",
            "home_score": 30, "away_score": 7,
        },
        {
            "season": 2023, "week": 2,
            "home_team": "KC", "away_team": "JAX",
            "home_score": 17, "away_score": 9,
        },
    ])


@pytest.fixture
def sample_rosters_df():
    return pd.DataFrame([
        {
            "player_id": "00-0033873", "player_name": "Patrick Mahomes",
            "position": "QB", "team": "KC", "week": 1, "season": 2023,
            "height": "6-3", "weight": 230, "college": "Texas Tech",
            "rookie_year": 2017,
        },
        {
            "player_id": "00-0031280", "player_name": "Travis Kelce",
            "position": "TE", "team": "KC", "week": 1, "season": 2023,
            "height": "6-5", "weight": 256, "college": "Cincinnati",
            "rookie_year": 2013,
        },
    ])


@pytest.fixture
def sample_weekly_data_df():
    return pd.DataFrame([
        {
            "player_id": "00-0033873", "player_display_name": "Patrick Mahomes",
            "position": "QB", "recent_team": "KC", "week": 1, "season": 2023,
            "passing_yards": 315, "passing_tds": 3, "interceptions": 0,
            "rushing_yards": 10, "fantasy_points": 35.5,
        },
        {
            "player_id": "00-0031280", "player_display_name": "Travis Kelce",
            "position": "TE", "recent_team": "KC", "week": 1, "season": 2023,
            "receiving_yards": 124, "receiving_tds": 1, "receptions": 9,
            "fantasy_points": 21.4,
        },
    ])


@pytest.fixture
def sample_pbp_df():
    return pd.DataFrame([
        {
            "game_id": "2023_01_KC_DET", "play_id": 1, "season": 2023, "week": 1,
            "posteam": "KC", "defteam": "DET", "play_type": "pass", "down": 1,
            "yards_gained": 12, "epa": 0.5, "success": 1,
            "fourth_down_converted": 0, "fourth_down_failed": 0,
            "third_down_converted": 0, "third_down_failed": 0,
        },
        {
            "game_id": "2023_01_KC_DET", "play_id": 2, "season": 2023, "week": 1,
            "posteam": "KC", "defteam": "DET", "play_type": "run", "down": 2,
            "yards_gained": 4, "epa": -0.1, "success": 0,
            "fourth_down_converted": 0, "fourth_down_failed": 0,
            "third_down_converted": 0, "third_down_failed": 0,
        },
    ])


@pytest.fixture
def sample_grades_df():
    return pd.DataFrame([
        {
            "player_name": "Patrick Mahomes", "position": "QB",
            "numeric_grade": 96.5, "letter_grade": "A+",
            "games_played": 17, "grade_category": "QB",
        },
        {
            "player_name": "Travis Kelce", "position": "TE",
            "numeric_grade": 91.2, "letter_grade": "A",
            "games_played": 15, "grade_category": "TE",
        },
    ])


# ---------------------------------------------------------------------------
# Mock coaching analytics
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_coaching_analytics():
    analytics = MagicMock()
    analytics.get_available_coaches.return_value = ["Andy Reid", "Kyle Shanahan"]
    analytics.coaching_data = {
        ("Andy Reid", 2023): {
            "teams": {"KC"},
            "games": [
                {"result": "W"}, {"result": "W"}, {"result": "L"},
                {"result": "W"}, {"result": None},
            ],
        },
        ("Kyle Shanahan", 2023): {
            "teams": {"SF"},
            "games": [
                {"result": "W"}, {"result": "W"}, {"result": "W"},
            ],
        },
    }
    analytics.analyze_roster_quality.return_value = {
        "overall_avg_grade": 75.0,
        "roster_tier": "Good",
        "qb_avg_grade": 85.0,
        "rb_avg_grade": 72.0,
        "wr_te_avg_grade": 78.0,
        "defense_avg_grade": 70.0,
    }
    analytics.get_letter_grade.side_effect = lambda score: (
        "A+" if score >= 95 else "A" if score >= 90 else "B+" if score >= 85
        else "B" if score >= 75 else "C"
    )
    return analytics


# ---------------------------------------------------------------------------
# Test client — injects an empty in-memory SQLite DB via get_db override.
# Routers find the DB empty and fall through to nflreadpy, which existing
# tests mock at the module level.
# ---------------------------------------------------------------------------

@pytest.fixture
def client(db_session):
    from main import app
    from database.session import get_db

    def _override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app, headers={"X-API-Token": "test-admin-token"}) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def _offline_slate_context(monkeypatch):
    """Keep the DEF slot and the ownership read off the network.

    `api.optimizer._attach_defense` trains `nfl_projections.defense` on
    nflreadpy data, which is a download. It already soft-fails when that
    cannot be had, so the suite would pass either way — but it would pass
    slowly, differently on a machine with network than on one without, and
    with the DEF slot holding whatever the real 2026 season happens to say.
    Tests that care about the projection stub it themselves.
    """
    try:
        from api import optimizer as api_optimizer
    except Exception:                      # pragma: no cover - import-time skew
        return
    monkeypatch.setattr(api_optimizer, "_attach_defense",
                        lambda pool, season, week: pool, raising=False)
    # `_attach_ownership` fetches footballguys.com. Same reasoning: it already
    # soft-fails, but a suite whose builds tilt against a live ownership page is
    # a suite whose results change every Friday.
    monkeypatch.setattr(api_optimizer, "_attach_ownership",
                        lambda pool, season, week: pool, raising=False)
