"""Stats a source never recorded must be missing, not zero."""

import pandas as pd
import pytest

from xpfpl import teams
from xpfpl.data import archive, history


def _rows(fixture: int, starts: float, xg: float, minutes: float = 90.0) -> list[dict]:
    return [{"season": "2022-23", "gw": fixture, "kickoff_time": f"2022-08-{fixture:02d}T14:00:00Z",
             "fixture": fixture, "element": k, "code": k, "name": f"p{k}", "position": 3, "team": k, "team_code": k,
             "opponent_team": 3 - k, "opp_code": 3 - k, "was_home": k == 1, "value": 50, "team_h_score": 1,
             "team_a_score": 0, "goals_scored": 1.0 if k == 1 else 0.0, "minutes": minutes, "starts": starts,
             "expected_goals": xg, "expected_assists": xg, "expected_goals_conceded": xg} for k in (1, 2)]


def test_unrecorded_xg_is_missing_not_zero():
    df = history._finalise(pd.DataFrame(_rows(1, starts=0, xg=0.0) + _rows(2, starts=1, xg=0.4)))
    first, second = df[df["fixture"] == 1], df[df["fixture"] == 2]
    assert first[history.XG_ERA_COLS].isna().all().all()
    assert second[history.XG_ERA_COLS].notna().all().all()
    assert first["goals_scored"].tolist() == [1.0, 0.0]      # everything else is kept


def test_a_recorded_match_without_chances_keeps_its_zeros():
    df = history._finalise(pd.DataFrame(_rows(1, starts=1, xg=0.0)))
    assert (df[history.XG_ERA_COLS[:3]] == 0).all().all()


@pytest.mark.skipif(not (archive.FPL / "2022-23").exists(), reason="needs the archive")
def test_2022_23_starts_recording_xg_part_way_through():
    df = history.load_past_season("2022-23")
    missing = df[df["expected_goals"].isna()]
    assert missing["fixture"].nunique() == 136 and missing["gw"].max() == 15
    assert (df.dropna(subset=["starts"]).groupby("fixture")["starts"].sum() == 22).all()


def test_corrected_xg_refits_the_cached_ratings():
    before = pd.DataFrame(_rows(1, starts=1, xg=0.0)).assign(
        kickoff_time=lambda d: pd.to_datetime(d["kickoff_time"], utc=True))
    assert teams._fingerprint(before) != teams._fingerprint(before.assign(expected_goals=float("nan")))
