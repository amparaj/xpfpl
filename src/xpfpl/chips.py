"""Simple, explainable chip rules built on top of the optimiser.

Each chip gets a "gain" in xP versus not playing it this gameweek, compared with a threshold
from config.py. Only one chip can be played per gameweek, so the biggest qualifying gain wins.
Chips come in two sets (GW1-19 and GW20-38); an unused chip about to expire is flagged.
"""

from dataclasses import dataclass

import pandas as pd

from xpfpl import config
from xpfpl.optimise import Plan, solve

CHIP_NAMES = {"wildcard": "Wildcard", "freehit": "Free Hit", "3xc": "Triple Captain", "bboost": "Bench Boost"}


@dataclass
class ChipAdvice:
    chip: str
    gain: float
    threshold: float
    expiring: bool
    reason: str
    better_later: bool = False  # a later GW in the horizon (same chip window) looks better
    later_gw: int | None = None  # the best later GW of the horizon in the same window (3xc/bboost)
    later_gain: float = 0.0  # its gain

    @property
    def recommended(self) -> bool:
        return self.gain >= self.threshold and not self.better_later


def available_chips(bs: dict, chips_used: list[dict], gw: int) -> dict[str, dict]:
    """Chips playable in `gw`: {name: chip window from bootstrap-static}."""
    out = {}
    for chip in bs["chips"]:
        if not chip["start_event"] <= gw <= chip["stop_event"]:
            continue
        used = any(c["name"] == chip["name"] and chip["start_event"] <= c["event"] <= chip["stop_event"]
                   for c in chips_used)
        if not used:
            out[chip["name"]] = chip
    return out


def window_warning(available: dict[str, dict], gw: int, spare: int | None = None) -> str | None:
    """A warning when the unused chips are running out of gameweeks to be played in (one per GW),
    or None while there's still room. `available` comes from `available_chips`."""
    spare = config.CHIP_SPARE_WEEKS if spare is None else spare
    if not available:
        return None
    stop = min(c["stop_event"] for c in available.values())
    left = [n for n, c in available.items() if c["stop_event"] == stop]
    weeks = stop - gw + 1
    if weeks > len(left) + spare:
        return None
    names = ", ".join(CHIP_NAMES.get(n, n) for n in left)
    chips_ = f"{len(left)} chip{'s' if len(left) > 1 else ''} left ({names})"
    gws = f"GW{gw}" if weeks == 1 else f"GW{gw}-{stop}"
    if weeks < len(left):
        return (f"{chips_} but only {weeks} GW{'s' if weeks > 1 else ''} ({gws}) to play them, one per GW: "
                f"{len(left) - weeks} will expire unused. Play the best one every week.")
    if weeks == len(left):
        return f"{chips_} and exactly {weeks} GW{'s' if weeks > 1 else ''} ({gws}): play one every week from now."
    return (f"{chips_} and {weeks} GWs ({gws}) to play them, one per GW: pick their weeks now, "
            f"they expire after GW{stop}.")


def fixture_counts(fixtures: list[dict], gameweeks: list[int], team_ids: list[int]) -> pd.DataFrame:
    """Teams x gameweeks matrix of fixture counts (0 = blank, 2 = double)."""
    counts = pd.DataFrame(0, index=team_ids, columns=gameweeks)
    for f in fixtures:
        if f["event"] in gameweeks:
            counts.loc[f["team_h"], f["event"]] += 1
            counts.loc[f["team_a"], f["event"]] += 1
    return counts


def _best_later(gains: dict[int, float]) -> tuple[int | None, float]:
    if not gains:
        return None, 0.0
    g = max(gains, key=gains.get)
    return g, float(gains[g])


def fixture_weeks(fixtures: list[dict], start: int, stop: int) -> dict[int, dict]:
    """The double and blank gameweeks from `start` to `stop`: {gw: {"doubles": [team ids],
    "blanks": [team ids]}}, normal weeks left out. Only fixtures FPL has dated count."""
    teams = {t for f in fixtures for t in (f["team_h"], f["team_a"])}
    out = {}
    for g in range(start, stop + 1):
        counts = dict.fromkeys(teams, 0)
        for f in fixtures:
            if f["event"] == g:
                counts[f["team_h"]] += 1
                counts[f["team_a"]] += 1
        doubles = sorted(t for t, n in counts.items() if n > 1)
        blanks = sorted(t for t, n in counts.items() if n == 0)
        if doubles or blanks:
            out[g] = {"doubles": doubles, "blanks": blanks}
    return out


@dataclass
class Verdict:
    """What to do with one chip this gameweek, in words. Display only: `advise` makes the call."""
    chip: str
    action: str  # "play", "close" (qualifies, but only just), "last" (expires this GW),
    #              "wait" (qualifies, but another chip is played this GW), "save"
    title: str
    detail: str

    @property
    def play(self) -> bool:
        return self.action in ("play", "close", "last")


def verdicts(advice: list[ChipAdvice], available: dict[str, dict], gw: int, captain: str | None = None,
             odds: dict | None = None, weeks: dict[int, dict] | None = None,
             team_names: dict[int, str] | None = None,
             calendar: dict[str, "ChipWeek"] | None = None) -> list[Verdict]:
    """Turn `advise`'s numbers into a plain call per chip: play it, play it but it's a close call,
    or save it and why. One chip a gameweek, so only the strongest that qualifies is played.
    `odds` = simulate.chip_odds, `weeks` = fixture_weeks (to say whether a double or blank is
    coming before the chip expires), `team_names` for those clubs, `calendar` = `schedule` by chip
    (a saved chip then names the week it's planned for)."""
    odds, weeks, team_names = odds or {}, weeks or {}, team_names or {}
    out, chosen = [], None
    for a in advice:
        name, stop = CHIP_NAMES[a.chip], available[a.chip]["stop_event"]
        what = f"{name} on {captain}" if a.chip == "3xc" and captain else name
        unit = {"3xc": "captain xP", "bboost": "bench xP"}.get(a.chip, "xP gained")
        numbers = f"{unit} {a.gain:.1f}, worth playing from {a.threshold:g}"
        planned = (calendar or {}).get(a.chip)
        if (planned is not None and planned.gw == gw and chosen is None
                and not (a.recommended or (a.expiring and a.gain > 0))):
            chosen = a.chip
            detail = (f"No week before GW{stop} reaches {a.threshold:g}, but the chip expires after GW{stop} and "
                      f"this is its best week left ({numbers}).")
            if planned.renews:
                detail += f" The second {name} arrives in GW{planned.renews}."
            out.append(Verdict(a.chip, "last", f"Play {what}: its best week before it expires", detail))
            continue
        if not (a.recommended or (a.expiring and a.gain > 0)):
            if planned is not None and planned.gw is not None and planned.gains[planned.gw] < a.threshold:
                why = (f"Planned for GW{planned.gw} ({planned.gains[planned.gw]:.1f} vs {a.gain:.1f} now): no week "
                       f"reaches {a.threshold:g}, but it must be played by GW{stop} or you lose it.")
            elif planned is not None and planned.gw is not None:
                why = f"Planned for GW{planned.gw} ({planned.gains[planned.gw]:.1f} vs {a.gain:.1f} now)."
            elif planned is not None and planned.best is not None and planned.best != gw:
                why = (f"No week of the plan reaches {a.threshold:g} (best GW{planned.best}, "
                       f"{planned.gains[planned.best]:.1f}; {a.gain:.1f} now).")
            elif a.better_later and a.later_gw:
                why = f"GW{a.later_gw} looks better ({a.later_gain:.1f} vs {a.gain:.1f} now)."
            else:
                why = f"Not worth it this week ({numbers})."
            out.append(Verdict(a.chip, "save", f"Save {name}", f"{why} It lasts until GW{stop}."))
            continue
        if chosen is not None:
            out.append(Verdict(a.chip, "wait", f"Not this week: {name}",
                               f"It's worth playing too ({numbers}), but you can only play one chip a week "
                               f"and {CHIP_NAMES[chosen]} is the better bet. It lasts until GW{stop}."
                               + (f" Planned for GW{calendar[a.chip].gw} instead."
                                  if calendar and a.chip in calendar and calendar[a.chip].gw else "")))
            continue
        chosen = a.chip
        if a.expiring and not a.recommended:
            out.append(Verdict(a.chip, "last", f"Play {what}: last chance",
                               f"It expires after GW{gw}, so any points it adds are a bonus ({numbers})."))
            continue
        if a.gain < a.threshold * (1 + config.CHIP_CLOSE_CALL):
            action, title = "close", f"Close call: {what}"
            detail = (f"It only just makes the cut ({numbers}). Playing it now is fine, "
                      f"and so is waiting for a better week.")
        else:
            action, title = "play", f"Play {what}"
            detail = f"It's well worth it ({numbers})."
        o = odds.get(a.chip)
        if o:
            detail += (f" In 8 simulations out of 10 it adds {o['p10']:.0f}-{o['p90']:.0f} points, and it "
                       f"reaches {o['threshold']:g} in {o['p_clear']:.0%} of them.")
            if o.get("p_beats_later") is not None:
                detail += f" This week beats every later week of the plan {o['p_beats_later']:.0%} of the time"
                detail += (", so a later week is more likely to be better." if o["p_beats_later"] < 0.5
                           else ".")
        if a.chip in ("3xc", "bboost", "freehit") and not a.expiring:
            kind, label = ("blanks", "blank") if a.chip == "freehit" else ("doubles", "double")
            coming = {g: w[kind] for g, w in weeks.items() if gw < g <= stop and w[kind]}
            if coming:
                g = min(coming)
                clubs = ", ".join(team_names.get(t, str(t)) for t in coming[g][:6])
                more = f" and {len(coming[g]) - 6} more" if len(coming[g]) > 6 else ""
                detail += (f" GW{g} is a {label} gameweek ({clubs}{more}) and comes before the chip expires "
                           f"after GW{stop}. {label.capitalize()}s are usually the best weeks for it.")
            else:
                detail += (f" No {label} gameweeks are scheduled before it expires after GW{stop}, so there's "
                           f"no obvious better week coming.")
        out.append(Verdict(a.chip, action, title, detail))
    return sorted(out, key=lambda v: not v.play)   # the chip to play first, then the rest in advise's order


def headline(verdicts_: list[Verdict], gw: int) -> tuple[str, str]:
    """One line for the top of the page: (kind, text), kind = "play" / "close" / "none"."""
    pick = next((v for v in verdicts_ if v.play), None)
    if pick is None:
        return "none", f"GW{gw}: no chip this week. Save them all."
    if pick.action == "close":
        return "close", f"GW{gw}: {pick.title[len('Close call: '):]}, but it's a close call."
    return "play", f"GW{gw}: {pick.title}."


@dataclass
class ChipWeek:
    """When to play one chip across the plan: what it adds in each GW of the horizon (inside its
    window) and the week the calendar gives it. Display only, like `verdicts`."""
    chip: str
    gains: dict[int, float]   # gw -> xP the chip adds that week (3xc: captain xP, BB: bench xP, FH: gain)
    threshold: float
    stop: int                 # last GW of its window
    gw: int | None = None     # the week the calendar gives it (None = no week of the calendar)
    beyond: tuple[int, int] | None = None   # (first, last) GW of its window past the calendar
    renews: int | None = None  # first GW of the chip's next window (the second set, GW20-38)
    planned_to: int | None = None   # last GW of the optimiser's plan; later weeks keep its final squad

    @property
    def must(self) -> bool:
        """Its window ends inside the calendar: play it in its best week or lose it."""
        return self.beyond is None

    @property
    def best(self) -> int | None:
        return max(self.gains, key=self.gains.get) if self.gains else None


CALENDAR_CHIPS = ("3xc", "bboost", "freehit")
CALENDAR_MAX = 8   # the longest calendar (GWs from now): forecasts further out are mostly noise


def calendar_weeks(gameweeks: list[int], available: dict[str, dict]) -> list[int]:
    """The GWs the chip calendar covers: the plan's, extended to the end of the latest-ending
    window of the calendar chips that ends within CALENDAR_MAX GWs (GW19 for the first set), so a
    chip that is about to expire always gets a week before it does."""
    gw = gameweeks[0]
    stops = [available[c]["stop_event"] for c in CALENDAR_CHIPS if c in available]
    end = max([gameweeks[-1]] + [s for s in stops if s - gw + 1 <= CALENDAR_MAX])
    return list(range(gw, end + 1))


def extend(players: pd.DataFrame, plan: Plan, gameweeks: list[int], extra: list[int],
           solve_kwargs: dict) -> Plan | None:
    """The weeks after the plan, with the plan's final squad and no transfers (best XI, captain and
    bench each week), as `myteam.outlook` does. `players` must carry xp_<gw> for `extra`."""
    if not extra:
        return None
    owned = solve_kwargs.get("current_squad") or {}
    squad = {p: owned.get(p, float(players.at[p, "price"])) for p in plan.squads.get(gameweeks[-1], plan.squad)}
    kwargs ={k: v for k, v in solve_kwargs.items() if k not in ("current_squad", "bank", "must_have", "banned")}
    return solve(players, extra, **kwargs, current_squad=squad, bank=plan.budget_left,
                 free_transfers=0, max_hits=0)


def week_gains(players: pd.DataFrame, gameweeks: list[int], plan: Plan, available: dict[str, dict],
               advice: list[ChipAdvice], solve_kwargs: dict, later: Plan | None = None,
               weeks: list[int] | None = None) -> dict[str, dict[int, float]]:
    """What each chip adds in every GW of the calendar (`weeks`, default the plan's) inside its
    window; weeks past the plan come from `later` (`extend`). The Wildcard is left out: its gain in
    a later week depends on the transfers made before it, so it's judged now only."""
    gw, now = gameweeks[0], {a.chip: a.gain for a in advice}
    weeks = weeks or gameweeks

    def source(g):
        return plan if g in plan.xp else later

    out = {}
    for chip in CALENDAR_CHIPS:
        if chip not in available:
            continue
        span = [g for g in weeks if g <= available[chip]["stop_event"] and source(g) is not None]
        if chip == "3xc":
            out[chip] = {g: float(players.at[source(g).captains[g], f"xp_{g}"]) for g in span}
        elif chip == "bboost":
            out[chip] = {g: float(source(g).bench_xp[g]) for g in span}
        else:
            kwargs = {**solve_kwargs, "unlimited_transfers": True}
            out[chip] = {g: float(now[chip]) if g == gw and chip in now
                         else float(solve(players, [g], **kwargs).xp[g] - source(g).xp[g]) for g in span}
    return out


def schedule(gains: dict[str, dict[int, float]], available: dict[str, dict], gameweeks: list[int],
             advice: list[ChipAdvice], windows: list[dict] | None = None,
             planned_to: int | None = None) -> list[ChipWeek]:
    """A chip calendar over `gameweeks` (`calendar_weeks`): one chip a GW, each chip in the week
    that adds the most, so that the chips' gains add up to the most. A chip gets a week only if it
    reaches its threshold there, or if its window ends inside the calendar: then it always gets
    its best week, since any gain beats letting it expire (GW19 for the first set). A chip
    `verdicts` plays this week keeps it; the others can take this week only to beat expiry (and
    `verdicts` then says to play it). `windows` = bootstrap-static `chips`, for when the next set
    starts; `planned_to` = the optimiser plan's last GW."""
    from itertools import product

    gw, last = gameweeks[0], gameweeks[-1]
    playing_now = next((a.chip for a in advice if a.recommended or (a.expiring and a.gain > 0)), None)
    rows = [ChipWeek(c, g, next(a.threshold for a in advice if a.chip == c), available[c]["stop_event"],
                     planned_to=planned_to)
            for c, g in gains.items()]
    for r in rows:
        if r.stop > last:
            r.beyond = (last + 1, r.stop)
        r.renews = min((w["start_event"] for w in windows or [] if w["name"] == r.chip
                        and w["start_event"] > r.stop), default=None)

    def options(r: ChipWeek) -> list[int | None]:
        if r.chip == playing_now:
            return [gw]
        weeks = [g for g, x in r.gains.items()
                 if (g != gw or (r.must and playing_now is None)) and (x >= r.threshold or (r.must and x > 0))]
        return weeks + [None]

    best, best_score = None, None
    for pick in product(*(options(r) for r in rows)):
        weeks = [g for g in pick if g is not None]
        if len(weeks) != len(set(weeks)):
            continue
        # A chip that expires inside the plan must be played: count playing it first, then the gains.
        score = (sum(1 for r, g in zip(rows, pick) if g is not None and r.must),
                 sum(r.gains[g] for r, g in zip(rows, pick) if g is not None))
        if best_score is None or score > best_score:
            best, best_score = pick, score
    for r, g in zip(rows, best or [None] * len(rows)):
        r.gw = g
    return sorted(rows, key=lambda r: (r.gw is None, r.gw or 0))


def calendar_lines(rows: list[ChipWeek], gw: int) -> list[str]:
    """The calendar in words, one line per chip."""
    out = []
    for r in rows:
        name = CHIP_NAMES[r.chip]
        unit = {"3xc": "captain xP", "bboost": "bench xP"}.get(r.chip, "xP gained")
        if r.gw is not None:
            when = "this week" if r.gw == gw else f"in GW{r.gw}"
            x = r.gains[r.gw]
            if x < r.threshold:
                line = (f"{name}: play {when}. No week reaches the bar of {r.threshold:g}, but it expires after "
                        f"GW{r.stop} and an unused chip is worth nothing. GW{r.gw} is its best week left "
                        f"({unit} {x:.1f}).")
            else:
                line = f"{name}: play {when} ({unit} {x:.1f}, bar {r.threshold:g})."
            if r.best is not None and r.best != r.gw:
                line += f" GW{r.best} adds more ({r.gains[r.best]:.1f}) but another chip has that week."
            if r.planned_to is not None and r.gw > r.planned_to:
                line += f" GW{r.gw} is beyond the plan and assumes no more transfers, so check again nearer the time."
        elif r.best is not None:
            line = (f"{name}: no week up to GW{max(r.gains)} reaches the bar of {r.threshold:g} "
                    f"(best is GW{r.best}, {unit} {r.gains[r.best]:.1f}). It lasts until GW{r.stop}, so keep checking.")
        else:
            line = f"{name}: there's no week in the plan to judge it on."
        if r.renews:
            line += f" The second {name} arrives in GW{r.renews}."
        out.append(line)
    return out


def advise(players: pd.DataFrame, gameweeks: list[int], plan: Plan, available: dict[str, dict],
           solve_kwargs: dict) -> list[ChipAdvice]:
    gw = gameweeks[0]
    advice = []
    discount = solve_kwargs.get("discount", config.DISCOUNT)
    bench_weight = solve_kwargs.get("bench_weight", config.BENCH_WEIGHT)

    def expiring(name: str) -> bool:
        return available[name]["stop_event"] == gw

    if "3xc" in available:
        cap_xp = players.at[plan.captains[gw], f"xp_{gw}"]
        later_gw, later = _best_later({g: players.at[plan.captains[g], f"xp_{g}"] for g in gameweeks[1:]
                                       if g <= available["3xc"]["stop_event"]})
        reason = f"captain xP {cap_xp:.1f}" + (f" (a later GW looks better: {later:.1f})" if later > cap_xp else "")
        advice.append(ChipAdvice("3xc", cap_xp, config.TRIPLE_CAPTAIN_MIN_XP, expiring("3xc"), reason,
                                 better_later=later > cap_xp, later_gw=later_gw, later_gain=later))

    if "bboost" in available:
        bench_xp = plan.bench_xp[gw]
        later_gw, later = _best_later({g: plan.bench_xp[g] for g in gameweeks[1:]
                                       if g <= available["bboost"]["stop_event"]})
        reason = f"bench xP {bench_xp:.1f}" + (f" (a later GW looks better: {later:.1f})" if later > bench_xp else "")
        advice.append(ChipAdvice("bboost", bench_xp, config.BENCH_BOOST_MIN_XP, expiring("bboost"), reason,
                                 better_later=later > bench_xp, later_gw=later_gw, later_gain=later))

    if "freehit" in available:
        kwargs = {**solve_kwargs, "unlimited_transfers": True}
        fh = solve(players, [gw], **kwargs)
        gain = fh.xp[gw] - plan.xp[gw]
        advice.append(ChipAdvice("freehit", gain, config.FREE_HIT_MIN_GAIN, expiring("freehit"),
                                 f"one-week squad xP {fh.xp[gw]:.1f} vs {plan.xp[gw]:.1f}"))

    if "wildcard" in available:
        kwargs = {**solve_kwargs, "unlimited_transfers": True}
        wc = solve(players, gameweeks, **kwargs)
        # Both sides as discounted xP after hits: the solver's objectives aren't comparable,
        # because a wildcard neither pays for hits nor banks a free transfer.
        gain = wc.value(gameweeks, discount, bench_weight) - plan.value(gameweeks, discount, bench_weight)
        advice.append(ChipAdvice("wildcard", gain, config.WILDCARD_MIN_GAIN, expiring("wildcard"),
                                 f"{len(gameweeks)}-GW rebuilt squad beats current plan by {gain:.1f} (discounted xP)"))

    return sorted(advice, key=lambda a: a.gain / a.threshold, reverse=True)
