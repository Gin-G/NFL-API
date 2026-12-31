"""Player breakdowns agree with the box score.

Checked against nflverse's 2025 totals for all 63 passers, 182 rushers and 385
receivers; these keep the plays that used to be miscounted.
"""
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from api.player_pbp import compute_qb_metrics, compute_receiver_metrics, compute_rush_metrics

NUMBERS = """season qb_dropback sack qb_scramble complete_pass interception touchdown pass_touchdown rush_touchdown
two_point_attempt success third_down_converted third_down_failed yardline_100 air_yards yards_after_catch
yards_gained passing_yards rushing_yards receiving_yards epa""".split()
WORDS = """posteam play_type passer_player_id passer_player_name rusher_player_id rusher_player_name
receiver_player_id receiver_player_name pass_location run_location run_gap""".split()


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    with Session(engine) as session:
        session.execute(text("CREATE TABLE play_by_play (%s)" % ", ".join(
            [f"{c} REAL" for c in NUMBERS] + [f"{c} TEXT" for c in WORDS])))
        yield session


def _plays(db, count, **play):
    row = {**{c: 0 for c in NUMBERS}, **dict.fromkeys(WORDS), "season": 2025, "yardline_100": 50, "posteam": "KC",
           "passing_yards": None, "rushing_yards": None, "receiving_yards": None, **play}
    for _ in range(count):
        db.execute(text(f"INSERT INTO play_by_play ({', '.join(row)}) VALUES ({', '.join(':' + c for c in row)})"), row)


QB = dict(passer_player_id="q", passer_player_name="Q")
RUN = dict(play_type="run", rusher_player_id="r", rusher_player_name="R")


def _season(db):
    throw = dict(QB, play_type="pass", qb_dropback=1, receiver_player_id="w", receiver_player_name="W")
    _plays(db, 20, **throw, complete_pass=1, yards_gained=10, passing_yards=10, receiving_yards=10)
    _plays(db, 1, **throw, complete_pass=1, yards_gained=10, passing_yards=10, receiving_yards=10, touchdown=1,
           pass_touchdown=1, posteam="LV")                                               # before he was traded
    _plays(db, 9, **throw)
    _plays(db, 1, **throw, interception=1, touchdown=1)                                  # returned for a score
    _plays(db, 1, **throw, two_point_attempt=1, complete_pass=1)
    _plays(db, 5, **QB, play_type="pass", qb_dropback=1, sack=1, yards_gained=-8)
    _plays(db, 1, **QB, play_type="qb_spike")
    _plays(db, 4, play_type="run", qb_dropback=1, qb_scramble=1, rusher_player_id="q", rusher_player_name="Q",
           yards_gained=7, rushing_yards=7)


def test_a_passer(db):
    _season(db)
    q = compute_qb_metrics(db, 2025)["q"]
    assert (q["dropbacks"], q["completions"], q["pass_yards"], q["pass_tds"], q["interceptions"], q["sacks_taken"]) == (
        40, 21, 210, 1, 1, 5)
    assert q["comp_pct"] == pytest.approx(21 / 32, abs=1e-3)  # the spike is an attempt, a sack is not
    assert q["scramble_rate"] == pytest.approx(4 / 40)


def test_a_receiver_keeps_both_clubs(db):
    _season(db)
    w = compute_receiver_metrics(db, 2025)["w"]
    assert (w["targets"], w["receptions"], w["rec_yards"], w["rec_tds"]) == (31, 21, 210, 1)


def test_a_runner(db):
    for gap, where, n in (("guard", "left", 4), (None, "middle", 4), ("tackle", "right", 1), ("end", "left", 1)):
        _plays(db, n, **RUN, run_gap=gap, run_location=where, yards_gained=5, rushing_yards=5)
    _plays(db, 1, **RUN, run_location="middle", yards_gained=12, touchdown=1)            # lost it: the defence scored
    _plays(db, 2, **{**RUN, "play_type": "qb_kneel"}, yards_gained=-1, rushing_yards=-1)
    r = compute_rush_metrics(db, 2025)["r"]
    assert (r["carries"], r["rush_yards"], r["rush_tds"]) == (13, 48, 0)
    assert r["inside_rate"] == pytest.approx(9 / 11, abs=1e-3)
    assert r["inside_rate"] + r["outside_rate"] == pytest.approx(1)
    assert r["negative_rate"] == 0
