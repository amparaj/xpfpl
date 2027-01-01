"""Streamlit dashboard for xP-FPL. Launch with `xpfpl app` (or `streamlit run src/xpfpl/app.py`)."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from html import escape
from pathlib import Path
from types import SimpleNamespace

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

from xpfpl import (chips, config, field, guide, horizon as horizons, live_view, market_view, match_view, models, myteam, news_view, price_view,
                   profile_view, review, simulate)
from xpfpl.data import api, cups
from xpfpl.data.history import load_matches
from xpfpl.myteam import load_my_team
from xpfpl.optimise import solve
from xpfpl.predict import predict_upcoming
from xpfpl.style import CLUB_COLOURS, CLUB_TEXT, DECIMAL, PERCENT, POINTS

SETTINGS_PATH = config.APP_SETTINGS_PATH  # data/ is gitignored, so your team id stays local
SERIES = "#2a78d6"   # one hue for single-series charts
MUTED = "#8a8984"    # reference lines (GW average)
FORECAST = "#d9822b"  # the model's forecast, next to the points actually scored
FDR_BG = {1: "#cde2fb", 2: "#9ec5f4", 3: "#6da7ec", 4: "#256abf", 5: "#104281"}  # sequential blue
FDR_FG = {1: "#0b0b0b", 2: "#0b0b0b", 3: "#0b0b0b", 4: "#ffffff", 5: "#ffffff"}
PHOTO_URL = "https://resources.premierleague.com/premierleague25/photos/players/110x140/{code}.png"
SHIRT_URL = "https://fantasy.premierleague.com/dist/img/shirts/standard/shirt_{team_code}{gk}-66.png"
PITCH_CSS = """<style>
.xp-pitch { max-width: 860px; margin: 0 auto; padding: 12px 8px 4px; border-radius: 10px 10px 0 0;
  background: repeating-linear-gradient(180deg, #2e8b47 0 58px, #29803f 58px 116px);
  box-shadow: inset 0 0 0 2px rgba(255,255,255,.35); }
.xp-bench { max-width: 860px; margin: 0 auto; padding: 6px 8px 8px; border-radius: 0 0 10px 10px;
  background: #dfe6e0; }
.xp-row { display: flex; justify-content: center; gap: 12px; margin: 6px 0 10px; }
.xp-card { position: relative; width: 110px; text-align: center; font-size: 12.5px; line-height: 1.4; }
.xp-face { width: 64px; height: 64px; margin: 0 auto 4px; border-radius: 50%; border: 3px solid;
  background: #f4f4f2 center 2px / 100% auto no-repeat; position: relative; }
.xp-shirt { background-size: 80% auto; background-position: center 55%; }
.xp-crest { position: absolute; width: 26px; right: -10px; bottom: -4px; }
.xp-name { font-weight: 700; font-size: 13.5px; padding: 1px 4px; border-radius: 4px 4px 0 0;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.xp-fix { padding: 0 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.xp-mid { padding: 0 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; background: #fff4d6;
  color: #5c4400; font-size: 11px; }
.xp-pts { background: #ffffff; color: #111111; padding: 0 4px; border-radius: 0 0 4px 4px; }
.xp-badge { position: absolute; top: 0; z-index: 1; min-width: 21px; height: 21px; padding: 0 4px;
  border-radius: 11px; font-size: 11.5px; font-weight: 700; line-height: 21px; }
.xp-cap { right: 8px; background: #111111; color: #ffffff; }
.xp-vc { right: 8px; background: #ffffff; color: #111111; border: 1px solid #111111; line-height: 19px; }
.xp-flag { left: 8px; color: #111111; cursor: help; }
.xp-order { font-size: 11.5px; font-weight: 700; color: #3d4a40; }
</style>"""
ACTIVE_CHIPS = {"None": None, "Wildcard": "wildcard", "Free Hit": "freehit",
                "Triple Captain": "3xc", "Bench Boost": "bboost"}
CHIP_LABELS = {v: k for k, v in ACTIVE_CHIPS.items() if v}

LOGO = Path(__file__).parent / "assets" / "logo-mark.png"
st.set_page_config(page_title="xP-FPL", page_icon=str(LOGO), layout="wide")
st.logo(str(LOGO), size="large")
st.markdown("""
<style>
[data-testid="stDataFrame"] [role="gridcell"],
[data-testid="stDataFrame"] [role="columnheader"] {
    font-size: 0.82rem;
    padding: 0.2rem 0.35rem;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- settings and cached data

def load_settings() -> dict:
    try:
        return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(**kwargs) -> None:
    settings = {**load_settings(), **kwargs}
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def stamp() -> tuple[float, ...]:
    """Changes whenever the data or any trained model changes, so cached results refresh."""
    paths = [config.MATCHES_PATH] + [models.path(n) for n in models.NAMES if n != "baseline"]
    return tuple(p.stat().st_mtime if p.exists() else 0.0 for p in paths)


@st.cache_data(ttl=600, show_spinner="Loading FPL data...")
def live_data_at() -> tuple[dict, list[dict], datetime]:
    """bootstrap-static, the fixture list, and when they were fetched."""
    return api.bootstrap(), api.fixtures(), datetime.now()


def live_data() -> tuple[dict, list[dict]]:
    bs, fx, _ = live_data_at()
    return bs, fx


@st.cache_data(show_spinner="Predicting xP...")
def predictions(horizon: int, model: str, data_stamp) -> tuple[pd.DataFrame, list[int]]:
    bs, fx = live_data()
    return predict_upcoming(horizon, model, bs, fx)


@st.cache_data(ttl=300, show_spinner="Loading your team...")
def my_team(team_id: int):
    bs, _ = live_data()
    return load_my_team(team_id, bs)


@st.cache_data(ttl=300, show_spinner="Loading your history...")
def manager(team_id: int) -> tuple[dict, dict, list[dict]]:
    return api.entry(team_id), api.entry_history(team_id), api.entry_transfers(team_id)


@st.cache_data(show_spinner="Optimising...")
def run_solve(horizon: int, model: str, gameweeks: tuple[int, ...], data_stamp, **kwargs):
    players, _ = predictions(horizon, model, data_stamp)
    return solve(players, list(gameweeks), **kwargs)


@st.cache_data(show_spinner="Looking further ahead...")
def further_predictions(model: str, weeks: int, data_stamp) -> tuple[pd.DataFrame, list[int]]:
    """A longer forecast for the horizon check only: it doesn't replace the saved one."""
    bs, fx = live_data()
    return predict_upcoming(weeks, model, bs, fx, save=False)


@st.cache_data(show_spinner="Trying other horizons...")
def run_horizon_check(model: str, data_stamp, chosen: int, **kwargs) -> pd.DataFrame:
    players, gameweeks = further_predictions(model, max(*config.HORIZON_CHECKS, chosen), data_stamp)
    return horizons.agreement(players, gameweeks, chosen, **kwargs)


def show_horizon_check(table: pd.DataFrame, players: pd.DataFrame, chosen: int) -> None:
    """Whether planning fewer or more weeks ahead would change this week's move."""
    text = horizons.verdict(table, chosen)
    if not text:
        return
    st.markdown(f"**Does the horizon matter this week?** {text}")
    if table["same"].all():
        return
    names = lambda ids: ", ".join(players.at[p, "name"] for p in ids) or "-"     # noqa: E731
    st.dataframe(pd.DataFrame({"Horizon": [f"{h} GWs" + (" (this plan)" if h == chosen else "") for h in table["horizon"]],
                               "Out": table["out"].map(names), "In": table["in"].map(names)}),
                 hide_index=True, width="stretch")


@st.cache_data(show_spinner="Solving for 0, 1, 2 and 3 transfers...")
def run_transfer_options(horizon: int, model: str, gameweeks: tuple[int, ...], data_stamp, **kwargs) -> pd.DataFrame:
    from xpfpl.optimise import transfer_options
    players, _ = predictions(horizon, model, data_stamp)
    return transfer_options(players, list(gameweeks), **kwargs).drop(columns="plan", errors="ignore")


def show_transfer_options(options: pd.DataFrame, players: pd.DataFrame, chosen: int) -> None:
    """The best plan with exactly 0-3 transfers this week, and what each one is worth."""
    if options.empty:
        return
    names = lambda ids: ", ".join(players.at[p, "name"] for p in sorted(ids, key=lambda p: players.at[p, "position"]))  # noqa: E731
    table = pd.DataFrame({
        "Transfers": options["transfers"],
        "Out": [names(o) or "-" for o in options["out"]],
        "In": [names(i) or "-" for i in options["in"]],
        "Hits": [f"-{config.HIT_COST * h}" if h else "" for h in options["hits"]],
        "xP after hits": options["xp"],
        "Gain": options["gain"],
        "Net": options["net"],
        "": ["the plan" if t == chosen else "" for t in options["transfers"]],
    })
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format=POINTS)
                                for c in ("xP after hits", "Gain", "Net")})
    st.caption(f"Each row is the best you can do with exactly that many transfers this week, keeping the squad "
               f"after that. **xP after hits** is the expected points over the horizon, minus {config.HIT_COST} for "
               "each extra transfer. **Gain** is how much better that is than making no transfers. **Net** is what "
               "the optimiser actually goes by. It's the gain, minus what a saved free transfer is worth "
               f"({options.attrs.get('ft_value', config.FT_VALUE):.2g} points this week, {_ft_value_note()}), "
               "adjusted for expected price changes. The plan picks the highest Net that your hit limit allows.")


def _ft_value_note() -> str:
    """How the value of rolling a free transfer is set, for captions."""
    if config.FT_VALUE_FLOOR >= config.FT_VALUE:
        return "a fixed setting"
    return (f"between {config.FT_VALUE_FLOOR:g} and {config.FT_VALUE:g}, lower when the squad doesn't need "
            "much fixing")


@st.cache_data(show_spinner="Checking chips...")
def run_chip_advice(horizon: int, model: str, data_stamp, team_id: int, available: tuple[str, ...], **kwargs):
    players, gameweeks = predictions(horizon, model, data_stamp)
    bs, _ = live_data()
    # The chips are judged against the same plan the page is showing, week-by-week planning included.
    plan = solve(players, gameweeks, **kwargs)
    # Each chip is in bs["chips"] twice (GW1-19 and GW20-38): take the window this GW is in.
    windows = {n: w for n, w in chips.available_chips(bs, [], gameweeks[0]).items() if n in available}
    base = {k: kwargs[k] for k in ("current_squad", "bank", "must_have", "banned")}
    advice = chips.advise(players, gameweeks, plan, windows, base)
    # The calendar runs to the end of the chips' window (GW19 for the first set) even when the
    # plan stops sooner: the weeks after the plan keep its final squad.
    weeks = chips.calendar_weeks(gameweeks, windows)
    if len(weeks) > len(gameweeks):
        players = predictions(len(weeks), model, data_stamp)[0]
    later = chips.extend(players, plan, gameweeks, weeks[len(gameweeks):], base)
    gains = chips.week_gains(players, gameweeks, plan, windows, advice, base, later, weeks)
    return advice, chips.schedule(gains, windows, weeks, advice, bs["chips"], gameweeks[-1])


@st.cache_data(show_spinner="Loading the simulations...")
def sim_draws(horizon: int, model: str, data_stamp) -> simulate.Draws | None:
    """The Monte Carlo `predict` saved with this forecast (simulate.py), if it covers next week."""
    players, gameweeks = predictions(horizon, model, data_stamp)
    bs, _ = live_data()
    draws = simulate.load(api.current_season(bs), gameweeks[0], model)
    return draws if draws is not None and gameweeks[0] in draws.gameweeks else None


@st.cache_data(show_spinner="Playing the alternatives through the same simulated weeks...")
def run_transfer_odds(horizon: int, model: str, gameweeks: tuple[int, ...], data_stamp, **kwargs) -> list[dict]:
    players, _ = predictions(horizon, model, data_stamp)
    draws = sim_draws(horizon, model, data_stamp)
    if draws is None:
        return []
    plan = run_solve(horizon, model, gameweeks, data_stamp, **kwargs)
    return simulate.transfer_odds(draws, players, list(gameweeks), plan, **kwargs)


def use_move(squad: list[int], ins: list[int] | None, outs: list[int], chip: str | None = None) -> None:
    """"Switch to" / "Keep this plan + chip" / "Play" (button callback, so it runs before the Plan Ahead form is drawn):
    sets the form's Always pick / Never pick to exactly the move (replacing what was there: the move
    was planned with those picks, so it already includes them), and the chip into "Chip active this
    GW", so the plan re-solves to it and "Save as my team" saves it. No signings = keep the squad
    (every current player forced in); `ins` None = the chip only."""
    state = st.session_state
    if ins is not None:
        state["plan_must_have"] = list(ins) if ins else list(squad)
        state["plan_banned"] = list(outs) if ins else []
    if chip:
        state["plan_chip"] = CHIP_LABELS[chip]


def clear_picks() -> None:
    """Button callback: empty Always pick / Never pick."""
    st.session_state["plan_must_have"] = []
    st.session_state["plan_banned"] = []


def forced_pick_problem(players: pd.DataFrame, squad: dict, must_have, banned, free_transfers: int,
                        max_hits: int, chip: str | None) -> str:
    """Why Always pick / Never pick can't be met (the solver only says "Infeasible")."""
    name, problems = players["name"].to_dict(), []
    both = [p for p in must_have if p in banned]
    if both:
        problems.append(", ".join(name.get(p, str(p)) for p in both) + " in both Always pick and Never pick")
    forced = players.loc[[p for p in must_have if p in players.index]]
    for pos, n in config.SQUAD_SIZE.items():
        k = int((forced["position"] == pos).sum())
        if k > n:
            problems.append(f"{k} {config.POSITIONS[pos]} in Always pick, a squad has {n}")
    for club, k in forced["team_name"].value_counts().items():
        if k > config.MAX_PER_CLUB:
            problems.append(f"{k} {club} players in Always pick, the limit is {config.MAX_PER_CLUB}")
    if chip not in ("wildcard", "freehit"):
        moves = max(sum(p not in squad for p in must_have), sum(p in squad for p in banned))
        if moves > free_transfers + max_hits:
            problems.append(f"the picks need {moves} transfers, with {free_transfers} free and "
                            f"{max_hits} penalties allowed (raise Free transfers or Max transfer penalties)")
    if not problems:
        problems.append("the budget, the 3-per-club rule or the squad shape can't fit them together")
    return "Always pick / Never pick can't all be met: " + "; ".join(problems) + "."


def show_monte_carlo(players: pd.DataFrame, plan, gw: int, gameweeks: tuple[int, ...], draws: simulate.Draws,
                     chip: str | None, odds: list[dict], squad: list[int] | None = None,
                     play_chips: list[str] = ()) -> None:
    """Plan Ahead's Monte Carlo: the team's simulated score, the captain options' odds and how the
    recommended move fares against the alternatives in the same simulated weeks, each with a "Use
    this move" button (`squad` = the current squad; `play_chips` = the Triple Captain / Bench Boost
    the chip advice says to PLAY, strongest first, offered alongside the move: one a week)."""
    position = players["position"].to_dict()
    week = simulate.team_score(draws, gw, plan.lineups[gw], plan.bench[gw], plan.captains[gw],
                               plan.vice_captains[gw], chip, position)["points"]
    q = np.percentile(week, [10, 50, 90])
    target = int(round(plan.xp[gw] / 10) * 10)
    st.markdown(f"**How GW{gw} could go** ({draws.sims:,} simulated gameweeks)")
    m = st.columns(4)
    m[0].metric("Likely range", f"{q[0]:.0f}-{q[2]:.0f}", help="8 weeks in 10 land in this range. One in ten "
                "goes lower and one in ten goes higher.")
    m[1].metric("Median", f"{q[1]:.0f}")
    m[2].metric("Average", f"{week.mean():.1f}", help="Usually a bit higher than the starting XI's xP, because "
                "the simulation also counts auto-subs and the vice-captain.")
    m[3].metric(f"Chance of {target}+", f"{(week >= target).mean():.0%}")
    hist = pd.DataFrame({"points": week})
    bars = alt.Chart(hist).mark_bar(color=SERIES, opacity=0.85).encode(
        x=alt.X("points:Q", bin=alt.Bin(step=5), title=f"Simulated GW{gw} points (captain, auto-subs, chip)"),
        y=alt.Y("count():Q", title="Simulated weeks"),
        tooltip=[alt.Tooltip("points:Q", bin=alt.Bin(step=5), title="Points"),
                 alt.Tooltip("count():Q", title="Weeks")])
    rule = alt.Chart(pd.DataFrame({"xp": [plan.xp[gw]]})).mark_rule(color=FORECAST, strokeWidth=2).encode(
        x="xp:Q", tooltip=[alt.Tooltip("xp:Q", title="XI xP", format=".2f")])
    st.altair_chart((bars + rule).properties(height=220), width="stretch")
    st.caption("The orange line is the starting XI's xP. Each simulated week plays out every match: who plays, "
               "who scores and assists, clean sheets, bonus and cards. Over all the simulations, each player "
               "averages his xP.")

    c = st.columns(2)
    xp = players.loc[plan.lineups[gw], f"xp_{gw}"].sort_values(ascending=False)
    options = list(dict.fromkeys([plan.captains[gw], *xp.index[:5]]))
    cap = simulate.captain_odds(draws, gw, options, 3 if chip == "3xc" else 2)
    c[0].markdown("**Captain options**")
    c[0].dataframe(pd.DataFrame({
        "Player": [players.at[e, "name"] + (" (C)" if e == plan.captains[gw] else "") for e in cap.index],
        "xP": [players.at[e, f"xp_{gw}"] for e in cap.index],
        "Middle 80%": [f"{a:.0f}-{b:.0f}" for a, b in zip(cap["pts_p10"], cap["pts_p90"])],
        "10+": cap["p_haul"].to_numpy(), "2 or fewer": cap["p_blank"].to_numpy(),
        "Best pick": cap["p_best"].to_numpy(),
    }), hide_index=True, width="stretch",
        column_config={"xP": st.column_config.NumberColumn(format=POINTS),
                       **{k: st.column_config.NumberColumn(format=PERCENT) for k in ("10+", "2 or fewer", "Best pick")}})
    c[0].caption("Points are the player's own, before doubling for the captaincy. **Best pick** is how often he "
                 "outscores everyone else on the list. The plan still captains the highest xP. These odds show "
                 "how close the call is.")
    label = simulate.moves_label(players, plan)
    c[1].markdown(f"**Is the plan ({label}) the right call?**")
    if odds:
        played = [g for g in gameweeks if g in draws.gameweeks]
        span = f"GW{played[0]}" + (f"-{played[-1]}" if len(played) > 1 else "")
        rolled = None if plan.transfers_in else plan.ft_value
        for o in odds:
            c[1].markdown(simulate.odds_verdict(label, o, span, rolled))
        c[1].dataframe(pd.DataFrame({
            "Option": [o["label"] for o in odds], "Transfers": [o["moves"] for o in odds],
            "Plan wins": [o["p_better"] for o in odds],
            "Option wins": [1 - o["p_better"] - o["p_tie"] for o in odds],
            "Plan vs option": [o["mean"] for o in odds],
            "Range": [f"{o['p10']:+.0f} to {o['p90']:+.0f}" for o in odds],
        }), hide_index=True, width="stretch",
            column_config={
                "Plan wins": st.column_config.NumberColumn(format=PERCENT, help="Share of simulations where the plan scores more."),
                "Option wins": st.column_config.NumberColumn(format=PERCENT, help="Share of simulations where this option scores more."),
                "Plan vs option": st.column_config.NumberColumn(
                    format="%+.1f", help="The plan's points minus this option's, on average. Below zero means the option scores more."),
                "Range": st.column_config.TextColumn(help="The same difference in 8 simulations out of 10.")})
        c[1].caption(f"Both teams play the same {draws.sims:,} simulated weeks over {span}, with the same injuries, "
                     "goals and clean sheets. Transfer hits are taken off, and later weeks count for a bit less, "
                     "as in the optimiser.")
        if squad is not None:
            also = c[1].selectbox("Play a chip with it?", [*play_chips, None], key="use_move_chip",
                                  format_func=lambda k: CHIP_LABELS[k] if k else "No chip",
                                  help="The chip advice says to play these this week. You can only play one, "
                                       "and the first is the strongest case.") if play_chips else None
            if also:
                c[1].button(f"Keep the plan and play {CHIP_LABELS[also]}", key="use_move_keep", on_click=use_move,
                            args=(squad, None, [], also))
            for i, o in enumerate(odds):
                c[1].button(f"Switch to: {o['moves']}" + (f" + {CHIP_LABELS[also]}" if also else ""),
                            key=f"use_move_{i}", on_click=use_move,
                            args=(squad, o["transfers_in"], o["transfers_out"], also))
            c[1].caption("**Switch to** fills in Always pick and Never pick"
                         + (" and the chip" if play_chips else "") + " above so the plan makes that move instead. "
                         f"Check it, then press **Save as my GW{gw} team**. To get the optimiser's own plan back, "
                         "clear those boxes.")
    else:
        c[1].caption("No other plan comes close enough to compare.")
    if "selected_by" in players:
        show_field(field.against(draws, gw, field.plan_team(plan, gw), players, chip=chip), players, odds)


def show_field(f: dict | None, players: pd.DataFrame, odds: list[dict] | None = None) -> None:
    """Against the field (field.py): the team's GW next to the average manager's in the same simulated
    weeks, the players it's most exposed to, and (Plan Ahead) each alternative's numbers. Display only."""
    if not f:
        return
    gw = f["gw"]
    st.markdown(f"**You against the average manager in GW{gw}**")
    st.caption("For information only. The plan still goes for the most xP, not for rank.")
    m = st.columns(3)
    m[0].metric("Chance you beat them", f"{f['p_beat']:.0%}",
                help="How often your team outscores the average manager in the simulations. "
                     "Those are the weeks your rank goes up.")
    m[1].metric("Points ahead or behind", f"{f['p10']:+.0f} to {f['p90']:+.0f}",
                help=f"8 simulations in 10 land in this range. The average is {f['margin']:+.1f}, but take that with "
                     "a pinch of salt: this model rates its own picks above the crowd's, so it flatters any team it "
                     "chose.")
    m[2].metric("Swing", f"±{f['sd']:.1f}", help="How far the gap usually moves either way. A bigger swing means a "
                "bolder team: more rank to win or lose.")
    name = players["name"].to_dict()
    c = st.columns(2)
    for col, key, title in ((c[0], "threats", "Popular players you don't have (or don't start)"),
                            (c[1], "differentials", "Your differentials")):
        rows = f.get(key) or []
        col.markdown(f"*{title}*")
        if rows:
            col.dataframe(pd.DataFrame({"Player": [name.get(r["element"], r["element"]) for r in rows],
                                        "Field EO": [r["eo"] for r in rows], "Yours": [r["share"] for r in rows],
                                        "Swing": [r["swing"] for r in rows]}),
                          hide_index=True, width="stretch",
                          column_config={"Field EO": st.column_config.NumberColumn(format=PERCENT),
                                         "Yours": st.column_config.NumberColumn(format="%.0f"),
                                         "Swing": st.column_config.NumberColumn(format="%+.2f")})
        else:
            col.caption("None.")
    if odds and any("field" in o for o in odds):
        st.dataframe(pd.DataFrame({
            "Option": [o["label"] for o in odds if "field" in o],
            "Transfers": [o["moves"] for o in odds if "field" in o],
            "Plan beats average": [o["field"]["a"]["p_beat"] for o in odds if "field" in o],
            "Option beats average": [o["field"]["b"]["p_beat"] for o in odds if "field" in o],
            "Plan swing": [o["field"]["a"]["sd"] for o in odds if "field" in o],
            "Option swing": [o["field"]["b"]["sd"] for o in odds if "field" in o],
        }), hide_index=True, width="stretch",
            column_config={k: st.column_config.NumberColumn(format=PERCENT)
                           for k in ("Plan beats average", "Option beats average")}
                          | {k: st.column_config.NumberColumn(format="±%.1f") for k in ("Plan swing", "Option swing")})
    st.caption("**Field EO** (effective ownership) is the share of managers who get a player's points, counting a "
               "captain twice. It comes from ownership, his chance of playing and a guess at captaincy, since FPL "
               "only publishes that after the deadline. **Yours** is 0 if he's benched or not in your team, 1 if he "
               "starts and 2 if he's captain. **Swing** is how much he could move you against the field. Below "
               "zero means you lose ground when he scores big. This is most useful for close calls, when two "
               "options are about a point apart.")


def settings_text(settings: dict | None, name: dict) -> str:
    """A saved team's Plan Ahead settings in a line: "3 GWs · ensemble · Wildcard · ..."."""
    if not settings:
        return ""
    ft = settings["free_transfers"]
    parts = [f"{settings['horizon']} GW{'s' if settings['horizon'] != 1 else ''}"
             + (" (auto)" if settings.get("horizon_auto") else ""), settings["model"],
             chips.CHIP_NAMES.get(settings["chip"], "no chip") if settings["chip"] else "no chip",
             f"{ft} free transfer{'s' if ft != 1 else ''}" + (" (estimated)" if settings["free_transfers_estimated"] else ""),
             f"bank £{settings['bank']:.1f}m", f"max {settings['max_hits']} penalt{'y' if settings['max_hits'] == 1 else 'ies'}",
             "week-by-week planning" if settings["plan_transfers"] else "one squad for the horizon",
             "price rises valued" if settings["value_prices"] else "price rises ignored"]
    for key, label in (("must_have", "always pick"), ("banned", "never pick")):
        if settings[key]:
            parts.append(f"{label} " + ", ".join(str(name.get(p, p)) for p in settings[key]))
    return " · ".join(parts)


def save_team_panel(me, plan, players: pd.DataFrame, gw: int, chip: str | None, season: str, model: str,
                    settings: dict) -> None:
    """Plan Ahead's "Save as my team": this plan's GW team, with the captain and vice open to
    change, to data/myteam/ (myteam.save_plan), with the `settings` it was planned with. The My
    Team tab and the website forecast it."""
    xi, name = plan.lineups[gw], players["name"].to_dict()
    st.markdown(f"**Save as my GW{gw} team**")
    c = st.columns([1.2, 1.2, 1], vertical_alignment="bottom")
    captain = c[0].selectbox("Captain", xi, index=xi.index(plan.captains[gw]), format_func=name.get)
    vices = [p for p in xi if p != captain]
    vice_default = plan.vice_captains[gw] if plan.vice_captains[gw] != captain else plan.captains[gw]
    vice = c[1].selectbox("Vice-captain", vices, index=vices.index(vice_default), format_func=name.get)
    if c[2].button(f"Save as my GW{gw} team", type="primary", width="stretch"):
        position = players["position"].to_dict()
        myteam.save_plan(season, gw, lineup=xi, bench=plan.bench[gw], captain=captain, vice=vice, chip=chip,
                         transfers_out=sorted(plan.transfers_out, key=position.get),
                         transfers_in=sorted(plan.transfers_in, key=position.get),
                         hits=0 if chip in ("wildcard", "freehit") else plan.hits,
                         bank=me.bank if chip == "freehit" else plan.budget_left, before=list(me.squad), model=model,
                         settings=settings)
        st.toast(f"Saved as your GW{gw} team. See the My Team tab.")
    shown = myteam.showing_gameweek(live_data()[0])
    later = f" My Team shows GW{shown} until it's finished, then switches to this one." if shown != gw else ""
    saved = myteam.saved_plan(season, gw)
    if saved is None:
        st.caption(f"You haven't saved a GW{gw} team yet, so My Team shows your GW{gw - 1} team." + later)
        return
    at = datetime.fromisoformat(saved["saved_at"]).astimezone()
    same = (saved["lineup"] == [int(p) for p in xi] and saved["bench"] == [int(p) for p in plan.bench[gw]]
            and (saved["captain"], saved["vice"]) == (captain, vice) and saved["chip"] == chip)
    moves = len(saved["transfers"])
    st.caption(f"Saved {at:%a %d %b %H:%M}: captain {name.get(saved['captain'], saved['captain'])}, "
               + (f"{moves} transfer{'s' if moves != 1 else ''}" if moves else "no transfers")
               + (". It matches this plan." if same else ". **It's different from this plan.** Save again to replace it.")
               + (f"  \nPlanned with: {settings_text(saved.get('settings'), name)}." if saved.get("settings") else "")
               + later)


def file_stamp(path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(ttl=300, show_spinner="Loading your team...")
def shown_team(team_id: int, gw: int, saved_stamp: float) -> dict | None:
    """My Team's team (myteam.shown_team): the saved one, else last week's; the locked-in one
    after the deadline. `saved_stamp` is the save file's mtime, so saving again refreshes it."""
    bs, _ = live_data()
    return myteam.shown_team(team_id, bs)


@st.cache_data(show_spinner="Loading the forecast...")
def my_forecast(season: str, gw: int, model: str, forecast_stamp: float):
    """The forecast saved for `gw` and its simulations (myteam.saved_forecast), as the website
    reads them. `forecast_stamp`: the saved forecast's mtime (each `predict` run rewrites it)."""
    return myteam.saved_forecast(season, gw, model)


@st.cache_data(show_spinner="Simulating your team...")
def team_outlook(team: dict, season: str, gw: int, model: str, forecast_stamp: float) -> dict:
    players, gameweeks, draws, _ = my_forecast(season, gw, model, forecast_stamp)
    return myteam.outlook(team, players, gameweeks, draws)


def spread_chart(spread: dict, xp: float, label: str) -> alt.Chart:
    """A simulate.spread histogram as bars, the xP as an orange rule."""
    h = spread["histogram"]
    bins = pd.DataFrame({"lo": [h["start"] + i * h["width"] for i in range(len(h["shares"]))], "share": h["shares"]})
    bins["hi"] = bins["lo"] + h["width"]
    bars = alt.Chart(bins).mark_bar(color=SERIES, opacity=0.85).encode(
        x=alt.X("lo:Q", title=label), x2="hi:Q",
        y=alt.Y("share:Q", title="Share of simulations", axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("lo:Q", title="From"), alt.Tooltip("share:Q", title="Share", format=".1%")])
    rule = alt.Chart(pd.DataFrame({"xp": [xp]})).mark_rule(color=FORECAST, strokeWidth=2).encode(
        x="xp:Q", tooltip=[alt.Tooltip("xp:Q", title="xP", format=".2f")])
    return (bars + rule).properties(height=220)


@st.cache_data(ttl=300, show_spinner="Loading gameweek...")
def gw_review(team_id: int, gw: int):
    bs, _ = live_data()
    points = review.gameweek_points(gw)
    r = review.review_picks(team_id, gw, bs, points)
    best, plan = review.hindsight_best(r["picks"], gw, r["chip"])
    return points, r, best, plan


@st.cache_data(show_spinner="Loading this model's forecasts for the season...")
def season_xp(season: str, model: str, data_stamp) -> pd.DataFrame:
    """gw, element, xp, source for every played gameweek: the forecast saved before each deadline,
    else an in-sample rebuild (review.season_forecasts)."""
    return review.season_forecasts(load_matches(), season, model)


def gw_xp(season: str, gw: int, model: str) -> tuple[pd.Series, str | None]:
    """One gameweek's xP per player, and where it came from (review.SAVED / review.REBUILT)."""
    week = season_xp(season, model, stamp())
    week = week[week["gw"] == gw]
    return week.set_index("element")["xp"], (week["source"].iloc[0] if len(week) else None)


@st.cache_data(show_spinner="Loading your season's picks...")
def team_forecasts(team_id: int, gws: tuple[int, ...], season: str, model: str, data_stamp) -> pd.DataFrame:
    """event, forecast, source: what the model expected your team to score each gameweek, as picked."""
    xp = season_xp(season, model, data_stamp)
    rows = []
    for gw in gws:
        week = xp[xp["gw"] == gw]
        if week.empty:
            continue
        picks = pd.DataFrame(api.entry_picks(team_id, gw)["picks"]).set_index("element")
        rows.append({"event": gw, "forecast": review.team_forecast(picks, week.set_index("element")["xp"]),
                     "source": week["source"].iloc[0]})
    return pd.DataFrame(rows, columns=["event", "forecast", "source"])


def xp_source_note(sources) -> str:
    """How to read past xP, given which sources were used."""
    sources = set(sources)
    if sources <= {review.SAVED}:
        return "xP is the forecast saved before each deadline, so it's exactly what this model said at the time."
    if review.SAVED in sources:
        return ("xP is the forecast saved before each deadline where there is one. For the other weeks it's "
                "worked out again by today's model. That model has already seen those weeks, so its numbers "
                "look a little better than they would have at the time.")
    return ("No forecast was saved before this deadline, so today's model works xP out again. It has already "
            "seen this season, so the numbers look a little better than they would have at the time.")


@st.cache_data(ttl=600)
def midweek_badges(season: str, gameweeks: tuple[int, ...]) -> dict[tuple[int, int], str]:
    """(team id, gw) -> "UCL Tue": each club's cup or European match before those gameweeks."""
    team_id = {t["code"]: t["id"] for t in live_data()[0]["teams"]}
    return {(team_id[code], gw): label for (code, gw), label in cups.badges(season, gameweeks).items()
            if code in team_id}


@st.cache_data(ttl=600)
def midweek_results(season: str, gw: int) -> pd.DataFrame:
    """The cup and European matches played before `gw`, one row each."""
    m = cups.matches(season)
    return m[(m["gw"] == gw) & m["finished"]]


def fixture_labels(bs: dict, fx: list[dict], gameweeks: list[int]) -> dict[tuple[int, int], str]:
    """(team id, gw) -> "ARS (H)" style label; blanks are missing and doubles are joined."""
    short = {t["id"]: t["short_name"] for t in bs["teams"]}
    out: dict[tuple[int, int], list[str]] = {}
    for f in fx:
        if f["event"] in gameweeks:
            out.setdefault((f["team_h"], f["event"]), []).append(f"{short[f['team_a']]} (H)")
            out.setdefault((f["team_a"], f["event"]), []).append(f"{short[f['team_h']]} (A)")
    return {k: ", ".join(v) for k, v in out.items()}


def fixture_difficulty(fx: list[dict], gameweeks: list[int]) -> dict[tuple[int, int], int]:
    """(team id, gw) -> FPL difficulty 1-5; a double gameweek takes the rounded mean of its fixtures."""
    out: dict[tuple[int, int], list[int]] = {}
    for f in fx:
        if f["event"] in gameweeks:
            out.setdefault((f["team_h"], f["event"]), []).append(f["team_h_difficulty"])
            out.setdefault((f["team_a"], f["event"]), []).append(f["team_a_difficulty"])
    return {k: round(sum(v) / len(v)) for k, v in out.items()}


def run_cli(command: str) -> bool:
    """Run `xpfpl <command>` in a subprocess and stream its output into the page."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONWARNINGS": "ignore"}
    with st.status(f"Running `xpfpl {command}`...", expanded=True) as status:
        box, lines = st.empty(), []
        proc = subprocess.Popen([sys.executable, "-m", "xpfpl", command], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=env)
        for line in proc.stdout:
            lines.append(line.rstrip())
            box.code("\n".join(lines[-25:]))
        ok = proc.wait() == 0
        status.update(label=f"`xpfpl {command}` {'finished' if ok else 'failed'}",
                      state="complete" if ok else "error", expanded=not ok)
    return ok


# ---------------------------------------------------------------- sidebar

bs, fx = live_data()
next_gw = api.next_gameweek(bs)
last_gw = api.last_finished_gameweek(bs)
season = api.current_season(bs)
events = {e["id"]: e for e in bs["events"]}
elements = pd.DataFrame(bs["elements"]).set_index("id")
team_short = {t["id"]: t["short_name"] for t in bs["teams"]}
team_colours = {t["id"]: CLUB_COLOURS.get(t["short_name"], "#d9dde3") for t in bs["teams"]}
team_text_colours = {t["id"]: CLUB_TEXT.get(t["short_name"], "#111111") for t in bs["teams"]}
team_colours_short = {team_short[team_id]: colour for team_id, colour in team_colours.items()}
team_text_colours_short = {team_short[team_id]: colour for team_id, colour in team_text_colours.items()}
player_label = {pid: f"{r.web_name} ({team_short[r.team]}, {config.POSITIONS[r.element_type]}, £{r.now_cost / 10:.1f})"
                for pid, r in elements.iterrows()}


def style_team_column(frame: pd.DataFrame, team_ids: pd.Series):
    """Add a readable club-colour accent to a displayed Team column."""
    def style(column: pd.Series) -> list[str]:
        if column.name != "Team":
            return [""] * len(column)
        return [f"background-color: {team_colours.get(team_id, '#d9dde3')}; "
                f"color: {team_text_colours.get(team_id, '#111111')}" for team_id in team_ids]
    return frame.style.apply(style, axis=0)


def countdown(delta) -> str:
    seconds = int(delta.total_seconds())
    days, seconds = divmod(seconds, 24 * 60 * 60)
    hours, seconds = divmod(seconds, 60 * 60)
    minutes, seconds = divmod(seconds, 60)
    clock = f"{hours}h {minutes}m {seconds:02d}s"
    return f"{days}d {clock}" if days else clock


@st.fragment(run_every="1s")
def gameweek_panel(data_gw: int) -> None:
    """The current gameweek's progress and the next deadline, redrawn every second (live FPL data is
    cached for 10 minutes, so match progress moves at that pace)."""
    bs_now, fx_now = live_data()
    gw_next = api.next_gameweek(bs_now)
    event = next(e for e in bs_now["events"] if e["id"] == gw_next)
    deadline = datetime.fromisoformat(event["deadline_time"].replace("Z", "+00:00")).astimezone()
    left = deadline - datetime.now().astimezone()
    st.metric(f"GW{gw_next} deadline · {deadline:%a %d %b %H:%M}",
              countdown(left) if left.total_seconds() > 0 else "passed")
    if left.total_seconds() <= 0:
        st.caption("Click **Refresh live FPL data** to move on to the next gameweek.")

    status = api.gameweek_status(bs_now, fx_now)
    gw = status["gw"]
    if status["phase"] == "pre-season":
        st.info(f"Season {season} hasn't started yet.")
    elif status["phase"] == "live":
        st.info(f"**GW{gw} is on.** {status['played']} of {status['matches']} matches played.")
        if status["last_kickoff"]:
            st.caption(f"The last match kicks off {status['last_kickoff'].astimezone():%a %d %b %H:%M}. Bonus points "
                       "go on an hour or two after the final whistle, and FPL confirms the data a few hours "
                       "after that.")
    elif status["phase"] == "checking":
        st.warning(f"**GW{gw} has finished**, but FPL is still checking bonus points and corrections. This "
                   "usually takes a few hours. Wait until it's done before fetching, or you'll keep the "
                   "unchecked numbers.")
    elif data_gw >= gw:
        st.success(f"**GW{gw} is done** and you've fetched it.")
    else:
        st.success(f"**GW{gw} is done.** Run steps 1-3 below to fetch it.")


with st.sidebar:
    st.title("xP-FPL")
    st.caption(f"Season {season}")
    settings = load_settings()
    team_id = st.number_input("FPL team id", min_value=0, step=1, value=int(settings.get("team_id", 0)),
                              help="The number in the URL of your FPL Points page.")
    if team_id and team_id != settings.get("team_id"):
        save_settings(team_id=int(team_id))
    secret = st.text_input("Website secret word", value=settings.get("my_team_secret", ""), type="password",
                           help="Before the deadline, the website's My Team page hides your players, captain, chip and "
                                "transfers. Visitors only see the numbers. Type this word on the site to see the "
                                "rest. It's case-sensitive, and a few words are safer than one. Changes apply the "
                                "next time you publish.")
    if secret.strip() != settings.get("my_team_secret", ""):
        save_settings(my_team_secret=secret.strip())

    data_gw = 0
    if config.MATCHES_PATH.exists():
        m = pd.read_parquet(config.MATCHES_PATH, columns=["season", "gw"])
        data_gw = int(m.loc[m["season"] == season, "gw"].max() or 0)

    gameweek_panel(data_gw)

    st.markdown("**Any time before a deadline:**")
    if st.button("Refresh live FPL data", width="stretch",
                 help="Gets the latest prices, injury news, fixtures and your team from FPL. The app otherwise "
                      "holds on to them for 5-10 minutes. Nothing is saved and you don't need to retrain."):
        st.cache_data.clear()
        st.rerun()
    st.caption(f"Last refreshed: **{live_data_at()[2]:%a %d %b %H:%M}**")

    st.divider()
    st.subheader("Data and model")
    default_model_path = models.path(config.MODEL)
    model_time = (datetime.fromtimestamp(default_model_path.stat().st_mtime)
                  if default_model_path.exists() else None)

    # The order to run them in: results feed the odds (matched to fixtures), and both feed training.
    st.markdown("**At the start of the season, and after each gameweek:**")
    st.write(f"Match data up to **GW{data_gw}** (last finished: GW{last_gw})")
    confirmed_gw = max((e["id"] for e in bs["events"] if e["data_checked"]), default=0)
    if data_gw < confirmed_gw:
        st.warning(f"GW{confirmed_gw} is complete. Run steps 1-3 below.")
    elif data_gw < last_gw:
        st.info(f"GW{last_gw} has finished, but FPL is still checking its data. Fetch once that's done.")
    elif model_time and config.MATCHES_PATH.stat().st_mtime > default_model_path.stat().st_mtime:
        st.warning("You have newer data than the model was trained on. Run step 3 (Retrain) to use it.")
    if st.button("1. Fetch match data", width="stretch",
                 help="Runs xpfpl fetch (about a minute). Downloads every player's stats from every finished "
                      "match, past seasons and this one, and saves them."):
        if run_cli("fetch"):
            st.cache_data.clear()
    if st.button("2. Fetch betting odds", width="stretch",
                 help="Runs xpfpl markets. Downloads Polymarket odds for every match since 2024-25. Takes a few "
                      "minutes the first time, less after that."):
        if run_cli("markets"):
            st.cache_data.clear()
    from xpfpl.data import markets as market_data
    odds_time = (datetime.fromtimestamp(market_data.MATCHES_PATH.stat().st_mtime)
                 if market_data.MATCHES_PATH.exists() else None)
    st.caption(f"Odds last fetched: **{odds_time:%a %d %b %H:%M}**" if odds_time
               else "Odds not fetched yet.")
    if st.button("3. Retrain", width="stretch",
                 help="Runs xpfpl train (about 30 seconds). Retrains the model on the match data and odds."):
        if run_cli("train"):
            st.cache_data.clear()
    st.caption(f"Model (`{config.MODEL}`) trained: **{model_time:%a %d %b %H:%M}**"
               if model_time else f"Model (`{config.MODEL}`): **not trained**")
    trained_models = models.trained()
    if len(trained_models) > 1:
        st.caption("Also trained: " + ", ".join(n for n in trained_models
                                                if n not in (config.MODEL, "baseline")) or "")
    if st.button("4. Publish the website", width="stretch",
                 help="Runs xpfpl publish (about a minute). Exports everything the website shows, builds it and "
                      "pushes it to GitHub Pages."):
        run_cli("publish")
    meta_path = config.SITE_DATA_DIR / "meta.json"
    st.caption(f"Website data exported: **{datetime.fromtimestamp(meta_path.stat().st_mtime):%a %d %b %H:%M}**"
               if meta_path.exists() else "Website not published yet.")

if not team_id:
    st.info("Enter your FPL team id in the sidebar to get started.")
    st.stop()
if not config.MATCHES_PATH.exists():
    st.warning("There's no match data yet. Run the three steps in the sidebar: **Fetch match data**, "
               "**Fetch betting odds**, then **Retrain**.")
    st.stop()

# The Guide's weekly routine, left to right: look back at the week, research, plan; then the season.
tab_guide, tab_live, tab_review, tab_players, tab_news, tab_prices, tab_markets, tab_plan, tab_myteam, tab_season = st.tabs(
    ["Guide", "Live Gameweek", "Gameweek Review", "Players & Fixtures", "Team News", "Prices", "Markets", "Plan Ahead",
     "My Team", "My Season"])

with tab_guide:
    guide.render()


# ---------------------------------------------------------------- plan ahead

@st.cache_data(ttl=86400, show_spinner=False)
def photo_urls(codes: tuple[int, ...]) -> dict[int, str | None]:
    """Premier League headshot per player code, or None where the CDN has no photo (~1 in 5)."""
    def check(code: int) -> str | None:
        url = PHOTO_URL.format(code=code)
        try:
            return url if requests.head(url, timeout=5).status_code == 200 else None
        except requests.RequestException:
            return None
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(codes, pool.map(check, codes)))


def show_pitch(players: pd.DataFrame, plan, gw: int, labels: dict, fdr: dict, midweek: dict | None = None) -> None:
    """The XI laid out by position on a pitch, then the bench in auto-sub order, as one HTML block.
    `midweek`: (team id, gw) -> "UCL Tue", a line under the fixture for a club that plays midweek."""
    midweek = midweek or {}
    col = f"xp_{gw}"
    squad = plan.lineups[gw] + plan.bench[gw]
    photos = photo_urls(tuple(sorted(int(elements.at[p, "code"]) for p in squad)))

    def card(p: int, note: str = "") -> str:
        r, e = players.loc[p], elements.loc[p]
        shirt = SHIRT_URL.format(team_code=e["team_code"], gk="_1" if r["position"] == 1 else "")
        photo = photos.get(int(e["code"]))
        club, club_text = team_colours.get(r["team"], "#d9dde3"), team_text_colours.get(r["team"], "#111111")
        level = fdr.get((r["team"], gw))
        fix_bg, fix_fg = (FDR_BG[level], FDR_FG[level]) if level else ("#f0efec", "#555555")
        badges = ""
        if p == plan.captains[gw]:
            badges += "<span class='xp-badge xp-cap'>C</span>"
        elif p == plan.vice_captains[gw]:
            badges += "<span class='xp-badge xp-vc'>V</span>"
        chance = r["chance"]
        if pd.notna(chance) and chance < 100:
            badges += (f"<span class='xp-badge xp-flag' style='background:{'#d0021b' if chance <= 25 else '#f5a623'}' "
                       f"title='{escape(str(e['news']), quote=True)}'>{int(chance)}</span>")
        face = (f"<div class='xp-face' style='border-color:{club};background-image:url({photo})'>"
                f"<img class='xp-crest' src='{shirt}' alt=''></div>" if photo else
                f"<div class='xp-face xp-shirt' style='border-color:{club};background-image:url({shirt})'></div>")
        return (f"<div class='xp-card' title='{escape(e['first_name'])} {escape(e['second_name'])} · "
                f"{r['team_name']} · £{r['price']:.1f}m'>{note}{badges}{face}"
                f"<div class='xp-name' style='background:{club};color:{club_text}'>{escape(r['name'])}</div>"
                f"<div class='xp-fix' style='background:{fix_bg};color:{fix_fg}'>"
                f"{labels.get((r['team'], gw), 'no fixture')}</div>"
                + (f"<div class='xp-mid'>{midweek[(r['team'], gw)]} midweek</div>" if (r["team"], gw) in midweek else "")
                + f"<div class='xp-pts'><b>{r[col]:.2f}</b> xP · £{r['price']:.1f}</div></div>")

    rows = "".join(
        "<div class='xp-row'>" + "".join(card(p) for p in plan.lineups[gw] if players.at[p, "position"] == pos)
        + "</div>" for pos in (1, 2, 3, 4))
    bench = "".join(card(p, f"<div class='xp-order'>{'GKP' if i == 0 else i}</div>")
                    for i, p in enumerate(plan.bench[gw]))
    st.html(PITCH_CSS + f"<div class='xp-pitch'>{rows}</div>"
            f"<div class='xp-bench'><div class='xp-row'>{bench}</div></div>")


def show_chip_calendar(calendar: list, gw: int, plan_gws: list[int]) -> None:
    """Which GW of the plan each chip is for: the words, then what it adds week by week."""
    weeks = sorted({g for r in calendar for g in r.gains} | set(plan_gws))
    span = f"GW{weeks[0]}-{weeks[-1]}" if len(weeks) > 1 else f"GW{weeks[0]}"
    st.markdown(f"**Chip calendar for {span}**")
    for line in chips.calendar_lines(calendar, gw):
        st.markdown(f"- {line}")
    table = pd.DataFrame({"Chip": [chips.CHIP_NAMES[r.chip] for r in calendar],
                          "Bar": [r.threshold for r in calendar],
                          **{f"GW{g}" + ("+" if g > plan_gws[-1] else ""): [r.gains.get(g) for r in calendar]
                             for g in weeks},
                          "Planned": [f"GW{r.gw}" if r.gw else "-" for r in calendar],
                          "Lasts until": [f"GW{r.stop}" for r in calendar]})

    def mark(row):
        r = calendar[row.name]
        return ["font-weight:700;background-color:rgba(0,160,80,0.18)" if c.rstrip("+") == f"GW{r.gw}" else
                ("color:#999" if c in cols and pd.notna(row[c]) and row[c] < r.threshold else "")
                for c in row.index]

    cols = [c for c in table.columns if c.startswith("GW")]
    st.dataframe(table.style.apply(mark, axis=1).format({c: "{:.1f}" for c in cols} | {"Bar": "{:g}"}, na_rep=""),
        hide_index=True, width="stretch")
    st.caption("Each number is how many points the chip would add that week. For Triple Captain that's the "
               "captain's xP, for Bench Boost the bench's xP, and for Free Hit the gain over your current squad. "
               "**Bar** is the gain a chip needs before it's worth playing. Grey weeks fall short of it, and the "
               "green week is when the chip is planned. The calendar runs until the chips expire, so a chip that "
               "never clears its bar still gets its best week instead of going to waste. Weeks marked + are "
               "beyond the plan and assume no more transfers. The Wildcard only looks at this week, because "
               "what it's worth later depends on the transfers you make before then.")


def show_chip_verdicts(advice: list, available: dict, gw: int, captain: str, chance: dict,
                       calendar: list, plan_gws: list[int]) -> None:
    """The chip call for this GW in plain words, near the top of Plan Ahead: one headline (play
    which chip, a close call, or none), then a line per chip with why, and a Play button."""
    if not available:
        return
    stop = max(c["stop_event"] for c in available.values())
    weeks = chips.fixture_weeks(fx, gw + 1, stop)
    verdicts = chips.verdicts(advice, available, gw, captain, chance, weeks,
                              {t["id"]: t["short_name"] for t in bs["teams"]}, {r.chip: r for r in calendar})
    kind, text = chips.headline(verdicts, gw)
    with st.container(border=True):
        {"play": st.success, "close": st.warning, "none": st.info}[kind](f"**Chips: {text}**")
        warning = chips.window_warning(available, gw)
        if warning:
            st.warning(warning)
        for v in verdicts:
            icon = {"play": ":material/check_circle:", "close": ":material/help:", "last": ":material/alarm:",
                    "wait": ":material/schedule:", "save": ":material/savings:"}[v.action]
            st.markdown(f"{icon} **{v.title}.** {v.detail}")
            if v.play:
                st.button(f"Play {chips.CHIP_NAMES[v.chip]} in GW{gw}", key=f"play_chip_{v.chip}",
                          on_click=use_move, args=([], None, [], v.chip),
                          help="Turns the chip on above and re-plans. Your transfers and Always/Never picks "
                               "stay as they are.")
        if calendar:
            show_chip_calendar(calendar, gw, plan_gws)
        st.caption("The rule is simple. Play a chip when it would add enough points this week, unless a later "
                   "week looks better. You can only play one chip a week. If a chip would otherwise expire unused, "
                   "it gets its best remaining week. The full numbers are at the bottom of the page under "
                   "\"Chips: the numbers behind the advice\".")


with tab_plan:
    me = my_team(int(team_id))
    # Always pick / Never pick belong to one gameweek's plan: a new gameweek starts them empty, or
    # last week's "Switch to" / "Keep" goes on forcing players in after their news has changed.
    if st.session_state.get("plan_picks_gw") != next_gw:
        clear_picks()
        st.session_state["plan_picks_gw"] = next_gw
    with st.form("plan"):
        c = st.columns([1, 1, 1.2, 1.2, 1, 1])
        horizon_choice = c[0].selectbox(
            "Horizon (GWs)", ["Auto", *range(1, 9)],
            help="How many gameweeks ahead to plan for. Each week further out counts "
                 f"for a bit less (x{config.DISCOUNT:g} per week).\n\n"
                 f"**Auto** picks it for you: {config.HORIZON} in a normal week, 1 on a Free Hit and "
                 f"{config.WILDCARD_HORIZON} on a Wildcard. The page also checks whether other horizons would "
                 "make the same move.\n\nPick a number to set it yourself.")
        choices = models.trained()
        model = c[1].selectbox("Model", choices,
                               index=choices.index(config.MODEL) if config.MODEL in choices else 0,
                               help="  ".join(f"{n}: {models.DESCRIPTIONS[n]}." for n in choices)
                               + "  Train the others with `xpfpl train --model <name>`.")
        chip_label = c[2].selectbox("Chip active this GW", list(ACTIVE_CHIPS), key="plan_chip",
                                    help="FPL doesn't show a chip you've turned on until the deadline, so set it here.")
        ft_choice = c[3].selectbox("Free transfers", [f"Estimated ({me.free_transfers})", 0, 1, 2, 3, 4, 5])
        bank = c[4].number_input("Bank (£m)", value=float(me.bank), step=0.1, format="%.1f")
        max_hits = c[5].number_input("Max transfer penalties", 0, 5, config.MAX_HITS,
                                     help=f"How many extra transfers you'll allow on top of your free ones. Each costs {config.HIT_COST} points.")
        c = st.columns([1, 1, 2])
        weekly = c[0].checkbox("Plan transfers week by week", value=config.PLAN_TRANSFERS,
                               help="Plans transfers for every week of the horizon, saving free transfers "
                                    "as FPL does. Off means one squad for the whole horizon.")
        value_prices = c[1].checkbox("Value price rises", value=bool(config.PRICE_WEIGHT),
                                     help="Leans a little towards players who look likely to rise in price.")
        c = st.columns(2)
        options = sorted(elements.index, key=lambda p: -elements.at[p, "total_points"])
        must_have = c[0].multiselect("Always pick", options, format_func=player_label.get, key="plan_must_have",
                                     help="Players the plan must include.")
        banned = c[1].multiselect("Never pick", options, format_func=player_label.get, key="plan_banned",
                                  help="Players the plan must leave out, for injury news, rotation worries or just a hunch.")
        st.form_submit_button("Update plan", type="primary")

    active = ACTIVE_CHIPS[chip_label]
    ft = me.free_transfers if isinstance(ft_choice, str) else ft_choice
    picked = horizons.choose(next_gw, active)
    auto = horizon_choice == "Auto"
    horizon = picked.horizon if auto else int(horizon_choice)
    players, gameweeks = predictions(horizon, model, stamp())
    gw = gameweeks[0]
    labels = fixture_labels(bs, fx, gameweeks)
    kwargs = dict(current_squad=me.squad, bank=round(bank, 1), must_have=tuple(must_have), banned=tuple(banned))
    keep = {**kwargs, "must_have": (), "banned": ()}    # no transfers: the squad as it is, whatever is forced
    planning = dict(plan_transfers=bool(weekly), pool_size=config.POOL_SIZE if weekly else None,
                    price_weight=config.PRICE_WEIGHT or 1.0 if value_prices else 0.0)

    extra = {"triple_captain_gw": gw} if active == "3xc" else {"bench_boost_gw": gw} if active == "bboost" else {}
    plan_gws = (gw,) if active == "freehit" else tuple(gameweeks)
    if active in ("wildcard", "freehit"):
        settings_now = dict(unlimited_transfers=True)
    else:
        settings_now = dict(**planning, free_transfers=ft, max_hits=int(max_hits), **extra)
    flagged = [p for p in must_have if p in players.index and players.at[p, "chance"] <= 25]
    if flagged:
        st.warning("Always pick forces in " + ", ".join(
            f"{players.at[p, 'name']} ({int(players.at[p, 'chance'])}% for GW{gw}: {elements.at[p, 'news']})"
            for p in flagged) + ". The plan has to keep them, so it benches them instead of selling them.")
        st.button("Clear Always pick / Never pick", on_click=clear_picks, key="clear_flagged_picks")
    picks_failed = False
    try:
        plan = run_solve(horizon, model, plan_gws, stamp(), **kwargs, **settings_now)
    except RuntimeError:
        if not (must_have or banned):
            raise
        # Impossible picks: say why, and plan without them (not saveable) so the page still works.
        picks_failed = True
        st.error(forced_pick_problem(players, me.squad, must_have, banned, ft, int(max_hits), active)
                 + " Below is the plan without them. You can't save it until the picks are fixed.")
        st.button("Clear Always pick / Never pick", on_click=clear_picks)
        kwargs = keep
        plan = run_solve(horizon, model, plan_gws, stamp(), **kwargs, **settings_now)
    hold = run_solve(horizon, model, plan_gws, stamp(), **keep, free_transfers=0, max_hits=0,
                     **({} if active in ("wildcard", "freehit") else extra))
    gain = sum(plan.xp.values()) - sum(hold.xp.values()) - config.HIT_COST * plan.total_hits

    available = {} if active else chips.available_chips(bs, me.chips_used, gw)
    advice, calendar = run_chip_advice(horizon, model, stamp(), int(team_id), tuple(sorted(available)), **kwargs,
                                       **planning, free_transfers=ft, max_hits=int(max_hits)) if available else ([], [])
    play_chips = [a.chip for a in advice if a.recommended and a.chip in ("3xc", "bboost")]   # strongest first
    draws = sim_draws(horizon, model, stamp())
    chance = {} if draws is None or not available else simulate.chip_odds(
        draws, plan, [g for g in plan_gws if g in draws.gameweeks], available, players["position"].to_dict())

    st.subheader(f"{me.name}: plan for GW{plan_gws[0]}" + (f"-{plan_gws[-1]}" if len(plan_gws) > 1 else ""))
    span = f"{len(plan_gws)} gameweek{'s' if len(plan_gws) != 1 else ''}"
    st.caption(f"Planning {span} ahead, chosen for you. {picked.reason}" if auto else
               f"Planning {span} ahead, your choice. Auto would pick {picked.horizon}.")
    m = st.columns(5)
    m[0].metric("Transfers", len(plan.transfers_in))
    m[1].metric("Transfer penalties", f"-{config.HIT_COST * plan.hits}" if plan.hits else "0")
    m[2].metric(f"xP gain vs no transfers ({len(plan_gws)} GW)", f"{gain:+.2f}",
                help="How many more points the plan expects than keeping this squad with no more transfers. "
                     "Includes any transfers pencilled in for later weeks.")
    m[3].metric(f"GW{gw} xP", f"{plan.xp[gw]:.2f}")
    m[4].metric("Bank after", f"£{plan.budget_left:.1f}m")
    if active:
        st.info(f"{chip_label} active for GW{gw}. "
                + ("Transfers are free this week. The plan starts from your squad at the last deadline, because "
                   "FPL doesn't show transfers you've made until the deadline. Check yours against the list below."
                   if active in ("wildcard", "freehit") else "The captain and bench below take it into account."))
    else:
        show_chip_verdicts(advice, available, gw, players.at[plan.captains[gw], "name"], chance, calendar, plan_gws)

    if plan.transfers_in:
        xp_cols = [f"xp_{g}" for g in plan_gws]
        outs = sorted(plan.transfers_out, key=lambda p: players.at[p, "position"])
        ins = sorted(plan.transfers_in, key=lambda p: players.at[p, "position"])
        st.dataframe(pd.DataFrame({
            "Out": [players.at[p, "name"] for p in outs],
            "Sell £": [me.squad[p] for p in outs],
            "Out xP": [players.loc[p, xp_cols].sum() for p in outs],
            "In": [f"{players.at[p, 'name']} ({players.at[p, 'team_name']})" for p in ins],
            "Buy £": [players.at[p, "price"] for p in ins],
            "In xP": [players.loc[p, xp_cols].sum() for p in ins],
        }), hide_index=True, width="stretch",
            column_config={"Sell £": st.column_config.NumberColumn(format="%.1f"),
                           "Buy £": st.column_config.NumberColumn(format="%.1f"),
                           "Out xP": st.column_config.NumberColumn(format=POINTS),
                           "In xP": st.column_config.NumberColumn(format=POINTS)})
    else:
        st.success("No transfer this week. Save it for later." if not active else "Keep the current squad.")

    if active not in ("wildcard", "freehit"):
        show_horizon_check(run_horizon_check(model, stamp(), len(plan_gws), **kwargs, **settings_now),
                           players, len(plan_gws))

    if plan.future_transfers:
        st.markdown("**Pencilled in for later weeks**")
        st.caption("Just a rough route. The plan starts again every week with new forecasts.")
        st.dataframe(pd.DataFrame([{
            "GW": g,
            "Out": ", ".join(players.at[p, "name"] for p in moves["out"]),
            "In": ", ".join(f"{players.at[p, 'name']} ({players.at[p, 'team_name']})" for p in moves["in"]),
            "Penalty": f"-{config.HIT_COST * moves['hits']}" if moves["hits"] else "",
        } for g, moves in sorted(plan.future_transfers.items())]), hide_index=True, width="stretch")
    for note in plan.notes:
        st.caption(note)
    if not active and not weekly:
        with st.expander("How many transfers? The best plan with 0, 1, 2 or 3 this week"):
            show_transfer_options(run_transfer_options(horizon, model, plan_gws, stamp(), **kwargs, **planning,
                                                       free_transfers=ft, max_hits=int(max_hits)),
                                  players, len(plan.transfers_in))

    view_gw = st.segmented_control("Show team for", [f"GW{g}" for g in plan_gws], default=f"GW{gw}")
    view_gw = int((view_gw or f"GW{gw}")[2:])
    st.caption(f"Formation {plan.formation(players, view_gw)} · XI xP {plan.xp[view_gw]:.2f} "
               f"(captain counted twice) · bench xP {plan.bench_xp[view_gw]:.2f}. Darker fixtures are harder. "
               "An orange or red badge is the player's chance of playing. A yellow line means his club plays "
               "a cup or European match that week. "
               + ("Later weeks use that week's planned squad." if plan.future_transfers
                  else "Later weeks assume the same squad."))
    show_pitch(players, plan, view_gw, labels, fixture_difficulty(fx, gameweeks),
               midweek_badges(season, tuple(gameweeks)))
    if picks_failed:
        st.caption(f"Fix Always pick / Never pick above to be able to save this as your GW{gw} team.")
    else:
        save_team_panel(me, plan, players, gw, active, season, model, settings={
            "horizon": int(horizon), "horizon_auto": auto, "model": model, "chip": active, "free_transfers": int(ft),
            "free_transfers_estimated": isinstance(ft_choice, str), "bank": round(float(bank), 1),
            "max_hits": int(max_hits), "plan_transfers": bool(weekly), "value_prices": bool(value_prices),
            "must_have": [int(p) for p in must_have], "banned": [int(p) for p in banned]})

    if draws is None:
        st.caption("There are no simulations for this forecast yet. Run `xpfpl predict` again to see the ranges.")
    else:
        chip_gw = {"triple_captain_gw": gw} if active == "3xc" else {"bench_boost_gw": gw} if active == "bboost" else {}
        odds = [] if active in ("wildcard", "freehit") else run_transfer_odds(
            horizon, model, plan_gws, stamp(), **kwargs, **planning, free_transfers=ft, max_hits=int(max_hits),
            **chip_gw)
        show_monte_carlo(players, plan, gw, plan_gws, draws, active if active in ("3xc", "bboost") else None, odds,
                         squad=[int(p) for p in me.squad], play_chips=play_chips)

    st.markdown("**Squad xP by gameweek**")
    squad_gw = plan.squads.get(view_gw, plan.squad)
    grid = players.loc[squad_gw, ["name", "team_name", "team", "position"]].copy()
    grid["position"] = grid["position"].map(config.POSITIONS)
    for g in gameweeks:
        grid[f"GW{g}"] = players.loc[squad_gw, f"xp_{g}"]
        grid[f"GW{g} fixture"] = [labels.get((players.at[p, "team"], g), "-") for p in squad_gw]
    grid["Total"] = players.loc[squad_gw, [f"xp_{g}" for g in gameweeks]].sum(axis=1)
    grid = grid.sort_values(["position", "Total"], ascending=[True, False], key=lambda s: s.map(
        {"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}) if s.name == "position" else s)
    grid_team_ids = grid["team"].copy()
    grid = grid.drop(columns=["team"])
    st.dataframe(style_team_column(
                 grid.rename(columns={"name": "Player", "team_name": "Team", "position": "Pos"}),
                 grid_team_ids),
                 hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format=POINTS)
                                for c in grid.columns if c.startswith("GW") and "fixture" not in c or c == "Total"})

    if active:
        st.markdown("**Chips**")
        st.write(f"{chip_label} is on, so you can't play another chip in GW{gw}.")
    elif available:
        with st.expander("Chips: the numbers behind the advice"):
            st.dataframe(pd.DataFrame([{
                "Chip": chips.CHIP_NAMES[a.chip], "Advice": "Play" if a.recommended else "Save",
                "Extra xP this GW": a.gain, "Bar": a.threshold,
                "Chance it clears the bar": chance.get(a.chip, {}).get("p_clear"),
                "Chance this week is best": chance.get(a.chip, {}).get("p_beats_later"),
                "Expires": f"after GW{available[a.chip]['stop_event']}",
            } for a in advice]), hide_index=True, width="stretch",
                column_config={"Extra xP this GW": st.column_config.NumberColumn(format=POINTS),
                               "Bar": st.column_config.NumberColumn(format=POINTS),
                               "Chance it clears the bar": st.column_config.NumberColumn(format=PERCENT),
                               "Chance this week is best": st.column_config.NumberColumn(format=PERCENT)})
            st.caption(
                "**Extra xP this GW** is what the chip would add: the captain's xP again for Triple Captain, the "
                "bench's xP for Bench Boost, and the gain from a fresh squad for Free Hit and Wildcard. "
                "**Bar** is the gain needed before the advice says play. The bars came from replaying past "
                "seasons, and the difference between good settings was small, so a near miss either way is a "
                "judgement call. The Wildcard's gain may look bigger than it is, because it's compared with never "
                "making another transfer. The two chance columns (Triple Captain and Bench Boost only) come from "
                "the simulations: how often the chip clears its bar, and how often this week beats every later "
                f"week of the plan. The plan only covers GW{plan_gws[0]}-{plan_gws[-1]}, but the double and blank "
                "check above looks at every fixture until the chip expires.")


# ---------------------------------------------------------------- my team

with tab_myteam:
    show_gw = myteam.showing_gameweek(bs)
    forecast_file = config.PREDICTIONS_DIR / season / f"gw{show_gw or 0:02d}_{config.MODEL}.csv"
    found = my_forecast(season, show_gw, config.MODEL, file_stamp(forecast_file)) if show_gw else None
    team = shown_team(int(team_id), show_gw, file_stamp(myteam.plan_path(season, show_gw))) if found else None
    if show_gw is None:
        st.info("The season is over.")
    elif found is None:
        st.info(f"There's no GW{show_gw} forecast yet. Open **Plan Ahead** or run `xpfpl predict` first.")
    elif team is None:
        st.info(f"You haven't picked a GW{show_gw} team yet. Pick one in **Plan Ahead** and press **Save as my GW{show_gw} team**.")
    else:
        players, gameweeks, _, _ = found
        out = team_outlook(team, season, show_gw, config.MODEL, file_stamp(forecast_file))
        weeks = {w["gw"]: w for w in out["weeks"]}
        first, name = weeks[show_gw], players["name"].to_dict()
        span = f"GW{gameweeks[0]}-{gameweeks[-1]}"
        st.subheader(f"{my_team(int(team_id)).name}: GW{show_gw}")
        if team["source"] == "saved":
            at = datetime.fromisoformat(team["saved_at"]).astimezone()
            moves = ", ".join(f"{name.get(t['out'])} -> {name.get(t['in'])}" for t in team["transfers"])
            st.caption(f"Saved from Plan Ahead {at:%a %d %b %H:%M}. "
                       + (f"Transfers: {moves}" + (f" (-{config.HIT_COST * team['hits']})" if team["hits"] else "")
                          + ". " if moves else "No transfers. ")
                       + (f"Chip: {chips.CHIP_NAMES[team['chip']]}. " if team["chip"] else "")
                       + "Save again in Plan Ahead to replace it."
                       + (f"  \nPlanned with: {settings_text(team.get('settings'), name)}." if team.get("settings") else ""))
        elif team["source"] == "locked":
            moves = ", ".join(f"{name.get(t['out'])} -> {name.get(t['in'])}" for t in team["transfers"])
            st.info(f"The GW{show_gw} deadline has passed, so this is the team you have in FPL"
                    + (f" (transfers: {moves}" + (f", -{config.HIT_COST * team['hits']}" if team["hits"] else "") + ")"
                       if moves else "")
                    + (f", with {chips.CHIP_NAMES[team['chip']]}" if team["chip"] else "")
                    + f". The forecast is the one saved before the deadline. Once GW{show_gw} has finished, this "
                    f"moves on to GW{show_gw + 1}.")
        else:
            st.info(f"You haven't saved a GW{show_gw} team yet, so this is your GW{show_gw - 1} team with no "
                    f"changes. To change it, pick a team in **Plan Ahead** and press "
                    f"**Save as my GW{show_gw} team**.")

        m = st.columns(5)
        m[0].metric(f"GW{show_gw} xP", f"{first['xp']:.2f}", help="Expected points for your starting XI, with the captain counted twice (three times with "
                    "Triple Captain, and the bench added with Bench Boost). Transfer hits aren't taken off.")
        if first["points"]:
            q = first["points"]
            m[1].metric("Likely range", f"{q['p10']:.0f}-{q['p90']:.0f}", help="8 weeks in 10 land in this range. "
                        "One in ten goes lower and one in ten goes higher.")
            m[2].metric("Median", f"{q['p50']:.0f}")
            m[3].metric(f"Chance of {first['target']}+", f"{first['p_target']:.0%}")
        m[4].metric(f"{span} xP" if len(gameweeks) > 1 else "xP after penalties", f"{out['total']['xp']:.2f}",
                    help="All the weeks added up, minus any transfer hits. Later weeks keep the same 15 players "
                         "and pick the best XI and captain each week.")
        if out["against"]:
            a = out["against"]
            st.markdown(f"**Your transfers** are worth {a['xp']:+.2f} xP over {span} after hits, compared with "
                        f"keeping your GW{show_gw - 1} squad"
                        + (f". They come out ahead in {a['p_better']:.0%} of simulations (8 in 10 land between "
                           f"{a['p10']:+.0f} and {a['p90']:+.0f})." if "p_better" in a else "."))
        show_field(out.get("field"), players)

        view = st.segmented_control("Show team for", [f"GW{g}" for g in gameweeks], default=f"GW{show_gw}",
                                    key="myteam_week")
        view = int((view or f"GW{show_gw}")[2:])
        w = weeks[view]
        shape = "-".join(str(sum(players.at[p, "position"] == k for p in w["lineup"])) for k in (2, 3, 4))
        st.caption(f"Formation {shape} · xP {w['xp']:.2f} · bench xP {w['bench_xp']:.2f}. "
                   + ({"saved": "As you saved it.", "locked": "As it is in FPL.", "carried": "Same as last week."}[team["source"]]
                      if view == show_gw else
                      f"The same 15 players{' (your squad from before the Free Hit)' if team['chip'] == 'freehit' else ''}, "
                      "with the best XI, bench order and captain for this week."))
        show_pitch(players, SimpleNamespace(lineups={view: w["lineup"]}, bench={view: w["bench"]},
                                            captains={view: w["captain"]}, vice_captains={view: w["vice"]}),
                   view, fixture_labels(bs, fx, gameweeks), fixture_difficulty(fx, gameweeks),
                   midweek_badges(season, tuple(gameweeks)))

        if out["sims"] is None:
            st.caption("There are no simulations for this forecast yet. Run `xpfpl predict` again to see the ranges.")
        else:
            st.markdown(f"**How it could go** ({out['sims']:,} simulated gameweeks)")
            c = st.columns(2)
            if w["points"]:
                c[0].altair_chart(spread_chart(w["points"], w["xp"], f"Simulated GW{view} points"), width="stretch")
            if out["total"]["points"] and len(gameweeks) > 1:
                c[1].altair_chart(spread_chart(out["total"]["points"], out["total"]["xp"],
                                               f"Simulated {span} total, after hits"), width="stretch")
            st.dataframe(pd.DataFrame([{
                "GW": r["gw"], "xP": r["xp"],
                "Likely range": f"{r['points']['p10']:.0f}-{r['points']['p90']:.0f}" if r["points"] else "-",
                "Median": r["points"]["p50"] if r["points"] else None,
                "Average": r["points"]["mean"] if r["points"] else None,
                "Captain": name.get(r["captain"]), "Bench xP": r["bench_xp"],
            } for r in out["weeks"]]), hide_index=True, width="stretch",
                column_config={**{k: st.column_config.NumberColumn(format=POINTS) for k in ("xP", "Average", "Bench xP")},
                               "Median": st.column_config.NumberColumn(format="%.0f")})
            st.caption("The orange line is the xP. The simulations also count auto-subs, the vice-captain and any "
                       "chip, so the average is usually a bit above it. Weekly scores don't take off transfer hits, "
                       "but the total does.")
            if out["captains"]:
                cap = pd.DataFrame(out["captains"])
                st.markdown(f"**Captain options, GW{show_gw}**")
                st.dataframe(pd.DataFrame({
                    "Player": [name.get(e) + (" (C)" if e == first["captain"] else "") for e in cap["element"]],
                    "Average": cap["mean"],
                    "Middle 80%": [f"{a:.0f}-{b:.0f}" for a, b in zip(cap["pts_p10"], cap["pts_p90"])],
                    "10+": cap["p_haul"], "2 or fewer": cap["p_blank"], "Best pick": cap["p_best"],
                }), hide_index=True, width="stretch",
                    column_config={"Average": st.column_config.NumberColumn(format=POINTS),
                                   **{k: st.column_config.NumberColumn(format=PERCENT)
                                      for k in ("10+", "2 or fewer", "Best pick")}})
                st.caption("Points are the player's own, before doubling for the captaincy. **Best pick** is how "
                           "often he outscores everyone else on the list.")

        st.markdown("**The squad**")
        squad = out["players"].set_index("element")
        grid = pd.DataFrame({"Player": players.loc[squad.index, "name"],
                             "Pos": players.loc[squad.index, "position"].map(config.POSITIONS),
                             "Team": players.loc[squad.index, "team_name"]})
        for g in gameweeks:
            grid[f"GW{g}"] = squad[f"xp_{g}"]
        grid["Total"] = squad["xp_total"]
        for col, label in (("pts_p10", "low"), ("pts_p90", "high"), ("p_haul", "10+"), ("p_blank", "2 or fewer"),
                           ("p_play", "plays")):
            if col in squad:
                grid[f"GW{show_gw} {label}"] = squad[col]
        grid = grid.sort_values(["Pos", "Total"], ascending=[True, False],
                                key=lambda s: s.map({"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}) if s.name == "Pos" else s)
        st.dataframe(style_team_column(grid, players.loc[grid.index, "team"]), hide_index=True, width="stretch",
                     column_config={**{c: st.column_config.NumberColumn(format=POINTS)
                                       for c in grid.columns if c.startswith("GW") and c[2:].isdigit() or c == "Total"},
                                    **{c: st.column_config.NumberColumn(format=PERCENT)
                                       for c in grid.columns if c.endswith(("10+", "2 or fewer", "plays"))},
                                    **{c: st.column_config.NumberColumn(format="%.0f")
                                       for c in grid.columns if c.endswith(("low", "high"))}})
        st.caption(f"**Low** and **high**: he scores below the low number one week in ten, and above the high "
                   f"number one week in ten. xP is the saved `{config.MODEL}` forecast for GW{show_gw}, whatever "
                   "Plan Ahead is set to, so it matches the website. After the deadline it's the last forecast "
                   "made before it. When the gameweek finishes this tab moves on to the next one. To look back "
                   "at how it went, see **Gameweek Review** and **My Season**.")


# ---------------------------------------------------------------- gameweek review

with tab_review:
    if not last_gw:
        st.info("No gameweek has finished yet.")
    else:
        _, history, _ = manager(int(team_id))
        played = [h["event"] for h in history["current"]]
        rgw = st.selectbox("Gameweek", sorted(played, reverse=True), format_func=lambda g: f"GW{g}")
        points, r, best, best_plan = gw_review(int(team_id), rgw)
        picks, h, ev = r["picks"], r["history"], events[rgw]

        m = st.columns(6)
        m[0].metric("Points", h["points"], f"{h['points'] - ev['average_entry_score']:+d} vs average")
        m[1].metric("GW average", ev["average_entry_score"])
        m[2].metric("Highest", ev["highest_score"])
        m[3].metric("GW rank", f"{h['rank']:,}" if h.get("rank") else "-")
        m[4].metric("Transfer penalties", f"-{h['event_transfers_cost']}" if h["event_transfers_cost"] else "0")
        m[5].metric("Chip", chips.CHIP_NAMES.get(r["chip"], "-"))

        net = h["points"] + h["event_transfers_cost"]  # points before transfer penalties
        xp, xp_source = gw_xp(season, rgw, model)
        if len(xp):
            forecast = review.team_forecast(picks, xp)
            f = st.columns(3)
            f[0].metric("Forecast for your team", f"{forecast:.1f}",
                        help="This model's xP for the XI you picked, with the captain counted twice (three times with "
                             "Triple Captain). The bench only counts with Bench Boost.")
            f[1].metric("Scored", net, help="Your points including auto-subs, before transfer hits.")
            f[2].metric("Scored − forecast", f"{net - forecast:+.1f}")
        st.markdown(f"**With hindsight**, the best XI and captain from your 15 would have scored **{best:.0f}**. "
                    f"You scored {net} before hits, so you left **{best - net:.0f}** on the table.")
        best_xi, best_cap = set(best_plan.lineups[rgw]), best_plan.captains[rgw]
        your_xi = set(picks.index[picks["multiplier"] > 0])
        your_cap = picks.index[picks["is_captain"]][0]
        notes = []
        if best_cap != your_cap:
            notes.append(f"Should have captained {picks.at[best_cap, 'name']} ({picks.at[best_cap, 'points']:.0f}) "
                         f"rather than {picks.at[your_cap, 'name']} ({picks.at[your_cap, 'points']:.0f})")
        starts = sorted(best_xi - your_xi, key=lambda p: -picks.at[p, "points"])
        benches = sorted(your_xi - best_xi, key=lambda p: picks.at[p, "points"])
        for on, off in zip(starts, benches):
            if picks.at[on, "points"] != picks.at[off, "points"]:  # equal points: the swap changes nothing
                notes.append(f"Should have started {picks.at[on, 'name']} ({picks.at[on, 'points']:.0f}) instead of "
                             f"{picks.at[off, 'name']} ({picks.at[off, 'points']:.0f})")
        if notes:
            st.markdown("\n".join(f"- {n}" for n in notes))
        if r["auto_subs"]:
            st.caption("Auto-subs: " + ", ".join(
                f"{player_label[s['element_in']].split(' (')[0]} on for {player_label[s['element_out']].split(' (')[0]}"
                for s in r["auto_subs"]))

        midweek_mins = cups.player_minutes_before(season, rgw, elements.reset_index()[["id", "code", "team_code"]])
        table = picks.assign(
            Role=["C" if c else "VC" if v else "" for c, v in zip(picks["is_captain"], picks["is_vice_captain"])],
            Status=["Starting" if m else "Bench" for m in picks["multiplier"]],
            Pos=picks["pos"].map(config.POSITIONS),
            xP=xp.reindex(picks.index).fillna(0.0),
            Midweek=midweek_mins.reindex(picks.index),
        )
        table["Points - xP"] = table["points"] - table["xP"]
        review_table = table[["Status", "Pos", "name", "team_name", "team", "Role", "minutes", "Midweek", "xP", "points",
                      "Points - xP", "counted"]].rename(columns={"name": "Player", "team_name": "Team",
                                            "team": "Team ID", "minutes": "Mins",
                                            "points": "Points", "counted": "Counted"})
        review_team_ids = review_table.pop("Team ID")
        st.dataframe(style_team_column(review_table, review_team_ids),
                     hide_index=True, width="stretch",
                     column_config={"xP": st.column_config.NumberColumn(format=POINTS),
                                    "Points - xP": st.column_config.NumberColumn(format="%+.2f"),
                                    **{c: st.column_config.NumberColumn(format="%d")
                                       for c in ("Mins", "Midweek", "Points", "Counted")}})
        st.caption(f"{xp_source_note([xp_source] if xp_source else [])} Model: {model}. **Midweek** is the "
                   "minutes he played in a cup or European match before this gameweek. It's empty if his club "
                   "didn't play one.")

        results = midweek_results(season, rgw)
        if len(results):
            club = {t["code"]: t["name"] for t in bs["teams"]}
            name = lambda code, fallback: club.get(int(code), fallback) if pd.notna(code) else fallback  # noqa: E731
            with st.expander(f"Midweek before GW{rgw}: {len(results)} cup and European matches"):
                st.markdown("\n".join(
                    f"- {cups.NAMES.get(m.tournament, m.tournament)}: {name(m.home_code, m.home_name)} "
                    f"{m.home_score:.0f}–{m.away_score:.0f} {name(m.away_code, m.away_name)}"
                    for m in results.itertuples()))

        st.markdown(f"**Top scorers in GW{rgw}**")
        top = points.join(xp.rename("xP")).nlargest(15, "points")
        top_table = pd.DataFrame({
            "Player": [player_label[p] for p in top.index],
            "Team": [team_short[elements.at[p, "team"]] for p in top.index],
            "Points": top["points"], "xP": top["xP"], "Mins": top["minutes"],
            "Owned": ["yes" if p in picks.index else "" for p in top.index],
            "Selected by %": pd.to_numeric(elements["selected_by_percent"], errors="coerce").reindex(top.index),
        })
        top_team_ids = elements.loc[top.index, "team"]
        st.dataframe(style_team_column(top_table, top_team_ids), hide_index=True, width="stretch",
                     column_config={"xP": st.column_config.NumberColumn(format=POINTS),
                                    "Points": st.column_config.NumberColumn(format="%d"),
                                    "Mins": st.column_config.NumberColumn(format="%d"),
                                    "Selected by %": st.column_config.NumberColumn(format=DECIMAL)})

        played_xp = points.join(xp.rename("xP"), how="inner")
        played_xp = played_xp[played_xp["minutes"] > 0]
        if len(played_xp):
            err = played_xp["xP"] - played_xp["points"]
            st.caption(f"How close the forecasts were in GW{rgw}, over the {len(played_xp)} players who played: "
                       f"off by {err.abs().mean():.2f} points on average (MAE), RMSE {(err ** 2).mean() ** 0.5:.2f}.")

        st.divider()
        match_view.render(season, rgw, bs, fx, xp)
        match_view.render_earlier(season)


# ---------------------------------------------------------------- my season

with tab_season:
    info, history, transfers = manager(int(team_id))
    hist = pd.DataFrame(history["current"])
    if hist.empty:
        st.info("No gameweeks played yet.")
    else:
        hist["average"] = hist["event"].map(lambda g: events[g]["average_entry_score"])
        latest = hist.iloc[-1]
        m = st.columns(5)
        m[0].metric("Total points", int(latest["total_points"]))
        m[1].metric("Overall rank", f"{int(latest['overall_rank']):,}")
        m[2].metric("Team value", f"£{latest['value'] / 10:.1f}m")
        m[3].metric("Bank", f"£{latest['bank'] / 10:.1f}m")
        m[4].metric("Points on bench", int(hist["points_on_bench"].sum()))

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Points per gameweek**")
            base = alt.Chart(hist).encode(x=alt.X("event:O", title="Gameweek"))
            bars = base.mark_bar(color=SERIES, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=24).encode(
                y=alt.Y("points:Q", title="Points"),
                tooltip=[alt.Tooltip("event:O", title="GW"), alt.Tooltip("points:Q", title="Points"),
                         alt.Tooltip("average:Q", title="GW average"),
                         alt.Tooltip("event_transfers_cost:Q", title="Transfer penalty")])
            avg = base.mark_line(color=MUTED, strokeDash=[4, 4], strokeWidth=2).encode(y="average:Q")
            dots = base.mark_point(color=MUTED, filled=True, size=40).encode(
                y="average:Q", tooltip=[alt.Tooltip("event:O", title="GW"),
                                        alt.Tooltip("average:Q", title="GW average")])
            st.altair_chart(bars + avg + dots, width="stretch")
        with c2:
            st.markdown("**Overall rank**")
            rank = alt.Chart(hist).mark_line(color=SERIES, strokeWidth=2, point=alt.OverlayMarkDef(
                color=SERIES, size=64, filled=True)).encode(
                x=alt.X("event:O", title="Gameweek"),
                y=alt.Y("overall_rank:Q", title="Overall rank", scale=alt.Scale(reverse=True, zero=False),
                        axis=alt.Axis(format="~s")),
                tooltip=[alt.Tooltip("event:O", title="GW"), alt.Tooltip("overall_rank:Q", title="Rank", format=",")])
            st.altair_chart(rank, width="stretch")

        forecasts = team_forecasts(int(team_id), tuple(int(g) for g in hist["event"]), season, model, stamp())
        hist = hist.merge(forecasts, on="event", how="left")
        hist["scored"] = hist["points"] + hist["event_transfers_cost"]      # before transfer penalties
        hist["vs_forecast"] = hist["scored"] - hist["forecast"]
        compared = hist[hist["forecast"].notna()]
        if len(compared):
            st.markdown("**Forecast against points scored**")
            f = st.columns(3)
            f[0].metric("Forecast, all season", f"{compared['forecast'].sum():.0f}",
                        help=f"This model's xP for the team you picked, added up over {len(compared)} gameweeks.")
            f[1].metric("Scored", f"{compared['scored'].sum():.0f}", help="Before transfer hits.")
            f[2].metric("Scored − forecast", f"{compared['vs_forecast'].sum():+.0f}",
                        f"{compared['vs_forecast'].mean():+.1f} a gameweek", delta_color="off")
            long = pd.concat([compared.assign(series="Scored", value=compared["scored"]),
                              compared.assign(series="Forecast", value=compared["forecast"])])
            chart = alt.Chart(long).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                x=alt.X("event:O", title="Gameweek"), xOffset=alt.XOffset("series:N", sort=["Forecast", "Scored"]),
                y=alt.Y("value:Q", title="Points"),
                color=alt.Color("series:N", sort=["Forecast", "Scored"], title=None, legend=alt.Legend(orient="top"),
                                scale=alt.Scale(domain=["Forecast", "Scored"], range=[FORECAST, SERIES])),
                tooltip=[alt.Tooltip("event:O", title="GW"), alt.Tooltip("forecast:Q", title="Forecast", format=".1f"),
                         alt.Tooltip("scored:Q", title="Scored"), alt.Tooltip("vs_forecast:Q", title="Scored − forecast",
                                                                              format="+.1f")])
            st.altair_chart(chart, width="stretch")
            st.caption("**Forecast** is this model's xP for the XI you picked, with the captain counted twice (three "
                       "times with Triple Captain) and the bench only with Bench Boost. **Scored** is your points "
                       "before transfer hits. "
                       + xp_source_note(compared["source"]))

        st.dataframe(hist[["event", "points", "forecast", "vs_forecast", "average", "rank", "overall_rank",
                           "event_transfers", "event_transfers_cost", "points_on_bench", "bank", "value"]].assign(
            bank=hist["bank"] / 10, value=hist["value"] / 10).rename(columns={
                "event": "GW", "points": "Points", "forecast": "Forecast", "vs_forecast": "vs forecast",
                "average": "GW avg", "rank": "GW rank",
                "overall_rank": "Overall rank", "event_transfers": "Transfers", "event_transfers_cost": "Hits",
                "points_on_bench": "Bench pts", "bank": "Bank £m", "value": "Value £m"}),
            hide_index=True, width="stretch",
            column_config={"Forecast": st.column_config.NumberColumn(format="%.1f"),
                           "vs forecast": st.column_config.NumberColumn(format="%+.1f",
                                                                        help="Points before hits, minus the forecast.")})

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Chips**")
            used = {(c["name"], c["event"]) for c in history["chips"]}
            rows = []
            for w in bs["chips"]:
                when = next((e for n, e in used if n == w["name"] and w["start_event"] <= e <= w["stop_event"]), None)
                rows.append({"Chip": chips.CHIP_NAMES.get(w["name"], w["name"]),
                             "Window": f"GW{w['start_event']}-{w['stop_event']}",
                             "Status": f"Used GW{when}" if when else "Available"})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption("FPL only shows a chip you've turned on for the next gameweek after the deadline.")
        with c2:
            st.markdown("**Transfers**")
            if transfers:
                st.dataframe(pd.DataFrame([{
                    "GW": t["event"],
                    "Out": player_label.get(t["element_out"], t["element_out"]).split(" (")[0],
                    "Sold £": t["element_out_cost"] / 10,
                    "In": player_label.get(t["element_in"], t["element_in"]).split(" (")[0],
                    "Bought £": t["element_in_cost"] / 10,
                } for t in transfers]), hide_index=True, width="stretch")
            else:
                st.write("No transfers yet.")


# ---------------------------------------------------------------- players and fixtures

with tab_players:
    players, gameweeks = predictions(horizon, model, stamp())
    c = st.columns([1.2, 1.5, 1, 1.3, 0.8])
    pos_f = c[0].multiselect("Position", list(config.POSITIONS.values()))
    team_f = c[1].multiselect("Team", sorted(team_short.values()))
    max_price = c[2].slider("Max price", 3.5, 16.0, 16.0, 0.5)
    search = c[3].text_input("Search name")
    avail_only = c[4].checkbox("Fit only", value=True, help="Hide players who are injured, doubtful or have left.")

    table = players.copy()
    table["Pos"] = table["position"].map(config.POSITIONS)
    if pos_f:
        table = table[table["Pos"].isin(pos_f)]
    if team_f:
        table = table[table["team_name"].isin(team_f)]
    table = table[table["price"] <= max_price]
    if search:
        table = table[table["name"].str.contains(search, case=False, na=False)]
    if avail_only:
        table = table[table["status"] == "a"]
    xp_cols = [f"xp_{g}" for g in gameweeks]
    minutes_cols = [c for c in ("xmins", "p_play") if c in table]    # only minutes-aware models
    if "rotation" in table and table["rotation"].notna().any():       # next GW's midweek factor
        table = table.assign(midweek=[f"×{f:.2f} ({cups.ROTATION_LABELS.get(g, g)})" if isinstance(g, str) else ""
                                      for f, g in zip(table["rotation_factor"], table["rotation"])])
        minutes_cols += ["midweek"]
    if "market_out" in table:                                         # next GW's betting odds, when listed
        table = table.assign(market_says=np.where(table["market_out"].fillna(False).astype(bool), "Likely out", ""),
                             mkt_anytime=table["mkt_anytime"] * 100)
        minutes_cols += ["mkt_anytime", "market_says"]
    range_cols = []
    if {"pts_p10", "pts_p90", "p_haul", "p_blank"} <= set(table.columns):     # the Monte Carlo, next GW
        table = table.assign(sim_range=[f"{a:.0f}-{b:.0f}" if pd.notna(a) else "" for a, b in
                                        zip(table["pts_p10"], table["pts_p90"])])
        range_cols = ["sim_range", "p_haul", "p_blank"]
    shown = table.sort_values("xp_total", ascending=False)[
        ["name", "team_name", "team", "Pos", "price", "selected_by", "chance"] + minutes_cols + xp_cols
        + ["xp_total"] + range_cols]
    shown["xp_per_m"] = shown["xp_total"] / shown["price"]
    shown_team_ids = shown["team"].copy()
    shown = shown.drop(columns=["team"])
    shown = shown.rename(columns={
        "name": "Player", "team_name": "Team", "team": "Team ID", "price": "£m", "selected_by": "Sel %",
        "chance": "Availability %", "xmins": f"xMins GW{gameweeks[0]}", "p_play": "P(plays)",
        "mkt_anytime": "Scorer odds %", "market_says": "Market says", "midweek": f"Midweek (GW{gameweeks[0]})",
        "xp_total": "Total xP", "xp_per_m": "xP per £m", **{f"xp_{g}": f"GW{g}" for g in gameweeks},
        "sim_range": f"GW{gameweeks[0]} range", "p_haul": "10+", "p_blank": "2 or fewer"})
    st.dataframe(style_team_column(shown, shown_team_ids),
        hide_index=True, width="stretch", height=420,
        column_config={**{f"GW{g}": st.column_config.NumberColumn(format=POINTS) for g in gameweeks},
                       "Total xP": st.column_config.NumberColumn(format=POINTS),
                       "xP per £m": st.column_config.NumberColumn(format="%.2f"),
                       f"xMins GW{gameweeks[0]}": st.column_config.NumberColumn(format="%.0f"),
                       "P(plays)": st.column_config.NumberColumn(format="%.2f"),
                       "Sel %": st.column_config.NumberColumn(format=DECIMAL),
                       "Availability %": st.column_config.NumberColumn(format=DECIMAL),
                       "Scorer odds %": st.column_config.NumberColumn(format=DECIMAL),
                       "10+": st.column_config.NumberColumn(
                           format=PERCENT, help=f"Chance he scores 10 or more in GW{gameweeks[0]}."),
                       "2 or fewer": st.column_config.NumberColumn(
                           format=PERCENT, help=f"Chance he scores 2 or fewer in GW{gameweeks[0]}, including not playing."),
                       f"GW{gameweeks[0]} range": st.column_config.TextColumn(
                           help="He scores in this range 8 weeks in 10."),
                       "£m": st.column_config.NumberColumn(format="%.1f")})
    st.caption(f"{len(shown)} players. xP is per gameweek. It takes FPL's injury flags into account and adds "
               "both matches together in a double gameweek. **Market says: Likely out** means the betting market "
               "gives him 6% or less to score. That nearly always means he's been ruled out, so his xP for the "
               "week is cut to a tenth. **Midweek** means his club played a cup or European match before the "
               "next gameweek, and his xP has been adjusted for how many minutes he played in it (see the Guide's "
               "glossary). **Range**, **10+** and **2 or fewer** come from simulating the gameweek thousands of "
               "times.")

    st.markdown("**A player's season: forecast against points**")
    season_rows = load_matches()
    season_rows = season_rows[season_rows["season"] == season]
    if season_rows.empty:
        st.caption("No gameweek of this season has been played yet.")
    else:
        default = int(players["xp_total"].idxmax()) if len(players) else None
        options = sorted(player_label, key=lambda p: player_label[p])
        chosen = st.selectbox("Player", options, index=options.index(default) if default in options else 0,
                              format_func=lambda p: player_label[p], key="player_season")
        actual = (season_rows[season_rows["element"] == chosen].groupby("gw")[["total_points", "minutes"]].sum())
        xp_all = season_xp(season, model, stamp())
        mine = xp_all[xp_all["element"] == chosen].set_index("gw")["xp"]
        gws_played = sorted(int(g) for g in season_rows["gw"].unique())
        detail = pd.DataFrame({"gw": gws_played}).assign(
            points=lambda d: d["gw"].map(actual["total_points"]).fillna(0),
            minutes=lambda d: d["gw"].map(actual["minutes"]).fillna(0),
            xp=lambda d: d["gw"].map(mine))
        detail["diff"] = detail["points"] - detail["xp"]
        known = detail[detail["xp"].notna()]
        f = st.columns(4)
        f[0].metric("Points", f"{detail['points'].sum():.0f}", help=f"{len(detail)} gameweeks")
        f[1].metric("Forecast (xP)", f"{known['xp'].sum():.1f}" if len(known) else "-")
        f[2].metric("Points − xP", f"{known['diff'].sum():+.1f}" if len(known) else "-")
        f[3].metric(f"Forecast for GW{gameweeks[0]}", f"{players.at[chosen, f'xp_{gameweeks[0]}']:.2f}"
                    if chosen in players.index else "-")
        base = alt.Chart(detail).encode(x=alt.X("gw:O", title="Gameweek"))
        bars = base.mark_bar(color=SERIES, cornerRadiusTopLeft=3, cornerRadiusTopRight=3, size=22).encode(
            y=alt.Y("points:Q", title="Points"),
            tooltip=[alt.Tooltip("gw:O", title="GW"), alt.Tooltip("points:Q", title="Points"),
                     alt.Tooltip("xp:Q", title="xP", format=".2f"), alt.Tooltip("minutes:Q", title="Minutes")])
        line = base.mark_line(color=FORECAST, strokeWidth=2, point=alt.OverlayMarkDef(color=FORECAST, size=50,
                                                                                      filled=True)).encode(
            y="xp:Q", tooltip=[alt.Tooltip("gw:O", title="GW"), alt.Tooltip("xp:Q", title="xP", format=".2f")])
        st.altair_chart(bars + line, width="stretch")
        st.caption("Bars are the points he scored, and the orange line is this model's xP for each week. "
                   + xp_source_note(xp_all.loc[xp_all["gw"].isin(known["gw"]), "source"].unique()))
        profile_view.render(season, chosen, bs, players[f"xp_{gameweeks[0]}"] if len(players) else pd.Series(dtype=float))

    st.markdown("**Fixtures ahead**")
    rows = {}
    for f in fx:
        if f["event"] in gameweeks:
            for team, opp, home, fdr in ((f["team_h"], f["team_a"], "H", f["team_h_difficulty"]),
                                         (f["team_a"], f["team_h"], "A", f["team_a_difficulty"])):
                rows.setdefault(team, {}).setdefault(f["event"], []).append((f"{team_short[opp]} ({home})", fdr))
    badge = midweek_badges(season, tuple(gameweeks))
    ticker = pd.DataFrame({f"GW{g}": {team_short[t]: (f"[{badge[(t, g)]}] " if (t, g) in badge else "")
                                       + (", ".join(l for l, _ in v.get(g, [])) or "blank")
                                       for t, v in rows.items()} for g in gameweeks})
    difficulty = pd.DataFrame({f"GW{g}": {team_short[t]: (sum(d for _, d in v[g]) / len(v[g]) if g in v else 0)
                                           for t, v in rows.items()} for g in gameweeks})
    ticker["Average Fixture Difficulty Rating"] = difficulty.replace(0, pd.NA).mean(axis=1).round(2)
    ticker = ticker.sort_values("Average Fixture Difficulty Rating")
    difficulty = difficulty.reindex(ticker.index)

    def colour(col: pd.Series) -> list[str]:
        if col.name == "Average Fixture Difficulty Rating":
            return [""] * len(col)
        return [f"background-color: {FDR_BG.get(round(d), '#f0efec')}; color: {FDR_FG.get(round(d), '#0b0b0b')}"
                for d in difficulty[col.name]]

    st.caption("Colours are FPL's fixture difficulty. A tag like [UCL Tue] means the club plays a cup or European "
               "match earlier that week (UCL Champions League, UEL Europa League, UECL Conference League, EFL "
               "League Cup). Days are UK time.")
    legend = st.columns(5)
    for difficulty_level, slot in enumerate(legend, start=1):
        slot.markdown(
            f"<div style='background:{FDR_BG[difficulty_level]};color:{FDR_FG[difficulty_level]};"
            f"padding:0.25rem 0.4rem;text-align:center;border-radius:2px;'>"
            f"{difficulty_level} · {'Easiest' if difficulty_level == 1 else 'Hardest' if difficulty_level == 5 else ''}</div>",
            unsafe_allow_html=True)
    st.dataframe(ticker.style.apply(colour).format({"Average Fixture Difficulty Rating": "{:.2f}"}), width="stretch",
                 height=38 * (len(ticker) + 1))


# ---------------------------------------------------------------- live gameweek

with tab_live:
    live_bs, live_fx = live_data()
    live_view.render(live_bs, live_fx, team_short)


# ---------------------------------------------------------------- team news

with tab_news:
    news_bs, _ = live_data()
    news_players, news_gws = predictions(horizon, model, stamp())
    try:
        news_me = my_team(int(team_id))
    except Exception:                      # a bad team id or FPL hiccup: show the news without your squad
        news_me = None
    news_view.render(news_bs, team_short, news_me, news_players[f"xp_{news_gws[0]}"],
                     news_players[[c for c in ("avail", "news_rule") if c in news_players]])


# ---------------------------------------------------------------- prices

with tab_prices:
    price_bs, _ = live_data()
    price_players, price_gws = predictions(horizon, model, stamp())
    try:
        price_me = my_team(int(team_id))
    except Exception:                      # a bad team id or FPL hiccup: show the market without your squad
        price_me = None
    price_view.render(price_bs, team_short, price_me, price_players[f"xp_{price_gws[0]}"])


# ---------------------------------------------------------------- markets

with tab_markets:
    market_bs, market_fx = live_data()
    market_view.render(market_bs, market_fx)
