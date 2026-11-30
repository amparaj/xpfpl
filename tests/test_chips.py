from xpfpl import chips

BS = {"chips": [{"name": n, "start_event": s, "stop_event": e}
                for n in ("wildcard", "freehit", "3xc", "bboost") for s, e in ((1, 19), (20, 38))]}


def _available(gw, used=()):
    return chips.available_chips(BS, [{"name": n, "event": e} for n, e in used], gw)


def test_no_warning_with_room_to_spare():
    # Three chips left (wildcard played in GW6), GW7: 13 weeks for 3 chips.
    assert chips.window_warning(_available(7, [("wildcard", 6)]), 7) is None
    # Six weeks for three chips is exactly three spare: the first week it warns.
    assert chips.window_warning(_available(13, [("wildcard", 6)]), 13) is None
    msg = chips.window_warning(_available(14, [("wildcard", 6)]), 14)
    assert msg.startswith("3 chips left (Free Hit, Triple Captain, Bench Boost) and 6 GWs (GW14-19)")


def test_warning_gets_stronger_as_weeks_run_out():
    used = [("wildcard", 6)]
    assert "play one every week" in chips.window_warning(_available(17, used), 17)
    msg = chips.window_warning(_available(18, used), 18)
    assert "only 2 GWs (GW18-19)" in msg and "1 will expire unused" in msg
    one = chips.window_warning(_available(19, used + [("freehit", 10), ("3xc", 12)]), 19)
    assert one.startswith("1 chip left (Bench Boost) and exactly 1 GW (GW19)")


def test_new_window_resets():
    # Everything used in the first half: the second half starts fresh, far from its deadline.
    used = [("wildcard", 6), ("freehit", 10), ("3xc", 12), ("bboost", 15)]
    assert chips.window_warning(_available(19, used), 19) is None
    assert chips.window_warning(_available(20, used), 20) is None
    assert chips.window_warning({}, 19) is None


def _double_and_blank():
    """A pool where clubs 1-6 double in GW7 and blank in GW6; GW8 is a normal week."""
    from tests.test_optimise import make_players
    players = make_players(gws=[6, 7, 8], seed=4)
    moved = players["team"] <= 6
    players.loc[moved, "xp_7"] = players.loc[moved, "xp_7"] * 2
    players.loc[moved, "xp_6"] = 0.0
    players["xp_total"] = players[["xp_6", "xp_7", "xp_8"]].sum(axis=1)
    return players


def test_triple_captain_and_bench_boost_wait_for_the_double():
    from xpfpl.optimise import solve
    players = _double_and_blank()
    plan = solve(players, [6, 7, 8], bank=100.0)
    advice = {a.chip: a for a in chips.advise(players, [6, 7, 8], plan, _available(6), {})}
    assert advice["3xc"].better_later and not advice["3xc"].recommended
    assert advice["bboost"].better_later and not advice["bboost"].recommended
    # The captain in the double week plays twice.
    cap = plan.captains[7]
    assert players.at[cap, "team"] <= 6


def test_a_blank_week_lineup_avoids_blanking_clubs():
    from xpfpl.optimise import solve
    players = _double_and_blank()
    plan = solve(players, [6, 7, 8], bank=100.0)
    xi, bench = players.loc[plan.lineups[6]], players.loc[plan.bench[6]]
    # A blanking starter is only there if nobody of his position on the bench plays this week.
    for pos in (1, 2, 3, 4):
        if (xi[xi["position"] == pos]["xp_6"] == 0).any():
            assert (bench[bench["position"] == pos]["xp_6"] == 0).all()


def _advice(chip, gain, threshold, **kw):
    return chips.ChipAdvice(chip, gain, threshold, kw.pop("expiring", False), "", **kw)


AVAIL = {n: {"stop_event": 19} for n in ("3xc", "bboost", "freehit", "wildcard")}


def test_verdict_close_call_and_no_double_coming():
    v = chips.verdicts([_advice("3xc", 6.1, 6.0)], AVAIL, 11, "Haaland", weeks={})
    assert v[0].action == "close" and v[0].title == "Close call: Triple Captain on Haaland"
    assert "No double gameweeks" in v[0].detail and "after GW19" in v[0].detail
    assert chips.headline(v, 11) == ("close", "GW11: Triple Captain on Haaland, but it's a close call.")


def test_verdict_clear_play_names_the_coming_double():
    weeks = {16: {"doubles": [1, 2], "blanks": []}, 25: {"doubles": [3], "blanks": []}}
    v = chips.verdicts([_advice("3xc", 8.0, 6.0)], AVAIL, 11, "Haaland", weeks=weeks,
                       team_names={1: "ARS", 2: "MCI"})
    assert v[0].action == "play" and "GW16 is a double gameweek (ARS, MCI)" in v[0].detail


def test_verdict_one_chip_a_week_and_reasons_to_save():
    advice = [_advice("bboost", 12.0, 8.0), _advice("3xc", 7.0, 6.0),
              _advice("freehit", 1.5, 18.0),
              _advice("wildcard", 40.0, 30.0, better_later=False)]
    advice.insert(2, chips.ChipAdvice("3xc", 5.0, 6.0, False, "", better_later=True, later_gw=13, later_gain=7.5))
    v = chips.verdicts(advice, AVAIL, 11)
    assert [x.action for x in v] == ["play", "wait", "save", "save", "wait"]
    assert "GW13 looks better (7.5 vs 5.0 now)" in v[2].detail
    assert "Not worth it this week" in v[3].detail
    assert chips.headline(v, 11)[0] == "play"


def test_verdict_expiring_chip_is_played_and_nothing_means_none():
    v = chips.verdicts([_advice("bboost", 3.0, 8.0, expiring=True)], {"bboost": {"stop_event": 11}}, 11)
    assert v[0].action == "last"
    assert chips.headline(chips.verdicts([_advice("freehit", 1.0, 18.0)], AVAIL, 11), 11)[0] == "none"


def test_fixture_weeks_finds_doubles_and_blanks():
    fx = [{"event": 5, "team_h": 1, "team_a": 2}, {"event": 5, "team_h": 3, "team_a": 4},
          {"event": 6, "team_h": 1, "team_a": 2}, {"event": 6, "team_h": 1, "team_a": 3}]
    assert chips.fixture_weeks(fx, 5, 6) == {6: {"doubles": [1], "blanks": [4]}}


WEEKS = [13, 14, 15, 16, 17, 18, 19]   # GW13 to the end of the first set's window


def test_calendar_runs_to_the_window_end_not_the_season():
    # The first set expires after GW19; GW20-38 is a different window, not more time.
    assert chips.calendar_weeks([13, 14, 15, 16, 17], _available(13)) == WEEKS
    assert chips.calendar_weeks([13, 14, 15, 16, 17], {"3xc": {"stop_event": 38}}) == [13, 14, 15, 16, 17]
    assert chips.calendar_weeks([20, 21, 22], _available(20)) == [20, 21, 22]   # GW38 is too far to see


def test_calendar_plays_every_expiring_chip_and_names_the_second_set():
    # The screenshot's case: BB best in GW17, 3xc in GW16, FH never near its bar of 18.
    gains = {"bboost": {13: 10.8, 14: 11.3, 15: 10.9, 16: 10.8, 17: 11.7, 18: 9.0, 19: 9.5},
             "3xc": {13: 5.9, 14: 5.6, 15: 6.0, 16: 6.1, 17: 5.8, 18: 5.0, 19: 5.5},
             "freehit": {13: 3.0, 14: 3.4, 15: 4.0, 16: 3.6, 17: 2.7, 18: 5.0, 19: 1.0}}
    advice = [_advice("bboost", 10.8, 8.0, better_later=True, later_gw=17, later_gain=11.7),
              _advice("3xc", 5.9, 6.0, better_later=True, later_gw=16, later_gain=6.1),
              _advice("freehit", 3.0, 18.0)]
    rows = chips.schedule(gains, _available(13), WEEKS, advice, BS["chips"], planned_to=17)
    cal = {r.chip: r for r in rows}
    assert cal["bboost"].gw == 17 and cal["3xc"].gw == 16
    assert cal["freehit"].gw == 18 and cal["freehit"].must and cal["freehit"].renews == 20
    lines = chips.calendar_lines(rows, 13)
    fh = next(x for x in lines if x.startswith("Free Hit"))
    assert "play in GW18" in fh and "expires after GW19" in fh and "second Free Hit arrives in GW20" in fh
    assert "past the plan's horizon" in fh
    v = {x.chip: x for x in chips.verdicts(advice, _available(13), 13, calendar=cal)}
    assert "Planned for GW17 (11.7 vs 10.8 now)" in v["bboost"].detail
    assert "Planned for GW18" in v["freehit"].detail and "must be played by GW19" in v["freehit"].detail


def test_calendar_resolves_a_clash_for_the_most_points():
    # Both want GW16; BB moves to its next-best week rather than 3xc losing its only qualifying one.
    avail = {"bboost": {"stop_event": 38}, "3xc": {"stop_event": 38}}
    gains = {"bboost": {13: 5.0, 14: 9.0, 15: 6.0, 16: 12.0, 17: 7.0},
             "3xc": {13: 4.0, 14: 4.0, 15: 4.0, 16: 9.0, 17: 4.0}}
    advice = [_advice("bboost", 5.0, 8.0), _advice("3xc", 4.0, 6.0)]
    cal = {r.chip: r for r in chips.schedule(gains, avail, [13, 14, 15, 16, 17], advice)}
    assert cal["3xc"].gw == 16 and cal["bboost"].gw == 14
    assert "GW16 adds more (12.0) but another chip has that week" in chips.calendar_lines([cal["bboost"]], 13)[0]


def test_calendar_unexpired_chip_below_its_bar_is_kept():
    avail = {"freehit": {"stop_event": 38}}
    rows = chips.schedule({"freehit": {13: 3.0, 14: 4.0}}, avail, [13, 14], [_advice("freehit", 3.0, 18.0)])
    assert rows[0].gw is None and "keep checking" in chips.calendar_lines(rows, 13)[0]


def test_calendar_keeps_this_weeks_call_and_can_play_an_expiring_chip_now():
    avail = {"3xc": {"stop_event": 19}, "bboost": {"stop_event": 15}}
    gains = {"3xc": {13: 9.0, 14: 5.0, 15: 5.0, 16: 5.0, 17: 5.0},
             "bboost": {13: 6.0, 14: 3.0, 15: 2.0}}
    advice = [_advice("3xc", 9.0, 6.0), _advice("bboost", 6.0, 8.0)]
    cal = {r.chip: r for r in chips.schedule(gains, avail, [13, 14, 15, 16, 17], advice)}
    assert cal["3xc"].gw == 13            # this week's verdict stands
    assert cal["bboost"].gw == 14         # below its bar, but it expires in GW15: best week left
    # Nothing played this week and the expiring chip's best week is now: the headline says play it.
    gains = {"freehit": {13: 6.0, 14: 3.0, 15: 2.0}}
    advice = [_advice("freehit", 6.0, 18.0)]
    cal = {r.chip: r for r in chips.schedule(gains, {"freehit": {"stop_event": 15}}, [13, 14, 15], advice)}
    assert cal["freehit"].gw == 13
    v = chips.verdicts(advice, {"freehit": {"stop_event": 15}}, 13, calendar=cal)
    assert v[0].action == "last" and chips.headline(v, 13)[0] == "play"


