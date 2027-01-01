"""How many gameweeks ahead to plan, chosen for you, and whether the answer depends on it.

The rule is deliberately plain. Replaying six seasons (2020-21 to 2025-26, four replays each), planning
3, 5 or 8 weeks ahead, letting the horizons vote, and stretching the plan to reach a blank or double all
finished within 13 points a season of each other, far inside the noise. So the horizon only changes when
the situation does: a Free Hit squad lasts one week, and a Wildcard squad lasts many (126 Wildcards
played from replayed squads scored 6.9 +- 2.9 more over the next 8 weeks planned over 5 than over 3; 8 was
no better than 5).

`agreement` is the useful part of trying several horizons by hand: it solves the same week at each of
`config.HORIZON_CHECKS` and says whether this week's move survives.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import pandas as pd

from xpfpl import config
from xpfpl.optimise import solve

LAST_GW = 38


@dataclass
class Choice:
    horizon: int
    reason: str          # one plain sentence


def choose(gw: int, chip: str | None = None) -> Choice:
    """The horizon for planning `gw`, given the chip active that week ("wildcard", "freehit", ...)."""
    if chip == "freehit":
        return Choice(1, "A Free Hit squad only lasts one gameweek.")
    if chip == "wildcard":
        want, reason = config.WILDCARD_HORIZON, "You keep a Wildcard squad for weeks, so more fixtures count."
    else:
        want, reason = config.HORIZON, ("Forecasts get much less reliable after that, and planning further ahead "
                                        "didn't score more in past seasons.")
    left = max(LAST_GW - gw + 1, 1)
    if left < want:
        return Choice(left, "That's every gameweek left this season.")
    return Choice(want, reason)


def agreement(players: pd.DataFrame, gameweeks: list[int], chosen: int, **solve_kwargs) -> pd.DataFrame:
    """This week's transfers at the chosen horizon and at each of `config.HORIZON_CHECKS`.

    `players` needs an xP column for every one of `gameweeks` (the longest horizon to try). One row
    per horizon: `horizon`, `out`, `in` (element ids) and `same`, whether it makes the chosen
    horizon's move.
    """
    horizons = sorted({h for h in (*config.HORIZON_CHECKS, chosen) if h <= len(gameweeks)})

    def one(h: int):
        gws = gameweeks[:h]
        frame = players.assign(xp_total=players[[f"xp_{g}" for g in gws]].sum(axis=1))
        plan = solve(frame, gws, **solve_kwargs)
        return sorted(plan.transfers_out), sorted(plan.transfers_in)

    with ThreadPoolExecutor(len(horizons)) as pool:      # CBC runs as its own process, so threads are enough
        moves = dict(zip(horizons, pool.map(one, horizons)))
    return pd.DataFrame([{"horizon": h, "out": out, "in": in_, "same": (out, in_) == moves[chosen]}
                         for h, (out, in_) in moves.items()])


def verdict(table: pd.DataFrame, chosen: int) -> str:
    """Whether the other horizons agree, in a sentence. Empty if there was nothing to compare."""
    others = table[table["horizon"] != chosen]
    if others.empty:
        return ""
    move = "make this move" if table.set_index("horizon").at[chosen, "in"] else "make no transfer"
    differ = [str(h) for h in others.loc[~others["same"], "horizon"]]
    if not differ:
        return f"Planning {_join([str(h) for h in others['horizon']], 'or')} gameweeks ahead would also {move}."
    if len(differ) == len(others):
        return "Every other horizon we tried gives a different answer, so treat this as a close call."
    return f"Planning {_join(differ, 'or')} gameweeks ahead gives a different answer, so it's a closer call."


def _join(words: list[str], last: str) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} {last} {words[-1]}"
