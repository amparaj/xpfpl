import pandas as pd
import pytest

from test_optimise import make_players
from xpfpl import config, horizon
from xpfpl.optimise import solve


@pytest.mark.parametrize("gw,chip,expected", [
    (10, None, config.HORIZON), (10, "bboost", config.HORIZON), (10, "freehit", 1),
    (10, "wildcard", config.WILDCARD_HORIZON), (37, None, 2), (38, "wildcard", 1), (38, "freehit", 1)])
def test_the_horizon_follows_the_chip_and_the_end_of_the_season(gw, chip, expected):
    assert horizon.choose(gw, chip).horizon == expected


def test_agreement_matches_solving_each_horizon():
    gws = list(range(10, 16))
    players = make_players(seed=1, gws=gws)
    start = solve(players, gws, bank=100.0)
    owned = {p: players.at[p, "price"] for p in start.squad}
    later = make_players(seed=2, gws=gws)
    kwargs = dict(current_squad=owned, bank=0.0, free_transfers=1)

    table = horizon.agreement(later, gws, 3, **kwargs).set_index("horizon")

    assert list(table.index) == [3, 4, 5, 6]
    assert table.at[3, "same"]
    for h in table.index:
        frame = later.assign(xp_total=later[[f"xp_{g}" for g in gws[:h]]].sum(axis=1))
        plan = solve(frame, gws[:h], **kwargs)
        assert table.at[h, "in"] == sorted(plan.transfers_in)
        assert table.at[h, "out"] == sorted(plan.transfers_out)


def _table(moves: dict, chosen: int) -> pd.DataFrame:
    return pd.DataFrame([{"horizon": h, "out": m, "in": m, "same": m == moves[chosen]} for h, m in moves.items()])


def test_the_verdict_says_who_disagrees():
    assert horizon.verdict(_table({3: [], 4: [], 5: []}, 3), 3) == (
        "Planning 4 or 5 gameweeks ahead would also make no transfer.")
    assert horizon.verdict(_table({3: [1], 4: [1], 5: [2]}, 3), 3).startswith("Planning 5 gameweeks ahead gives")
    assert "close call" in horizon.verdict(_table({3: [1], 4: [2], 5: []}, 3), 3)
    assert horizon.verdict(_table({1: [1]}, 1), 1) == ""
