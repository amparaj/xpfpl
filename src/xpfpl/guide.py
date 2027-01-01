"""The dashboard's Guide tab: how xP-FPL works and what the terms mean, for FPL players new to ML."""

import altair as alt
import pandas as pd
import streamlit as st

from xpfpl import backtest, config, distribution, eda, models, tune, validate
from xpfpl.features import FEATURES, PLAYER_STATS, SEQ_LEN, WINDOWS
from xpfpl.style import POINTS

# Two series, so two hues: the model and the yardstick it has to beat. Grey is for reference
# marks only (perfect hindsight, the y = x line), never for a series.
MLP_COLOUR = "#2a78d6"
BASE_COLOUR = "#b8541a"
MUTED = "#8a8984"
MODEL_LABELS = {
    "mlp": "MLP",
    "components": "Components",
    "embed": "Embedding",
    "sequence": "Sequence",
    "gbm": "LightGBM",
    "xmins": "xMins",
    "ensemble": "Ensemble",
    "dist": "Distribution",
    "baseline": "Baseline",
    "FPL xP": "FPL's own xP",
}


def _names(report: dict) -> tuple[str, str]:
    """The model this report is about, and the yardstick it is compared with."""
    return report.get("primary", "MLP"), report.get("reference", "Baseline")


def _scale(report: dict) -> alt.Scale:
    primary, reference = _names(report)
    return alt.Scale(domain=[primary, reference], range=[MLP_COLOUR, BASE_COLOUR])

def _midweek_factors() -> str:
    """The default model's midweek factors in words, if `xpfpl train` / `xpfpl cups` has fitted them."""
    from xpfpl.data import cups
    table = cups.factors(config.MODEL)
    if not table:
        return "They haven't been fitted yet: run `xpfpl cups` or retrain."
    parts = [f"{cups.ROTATION_LABELS.get(k, k)} ×{v:.2f}" for k, v in table.items()]
    return f"For this model ({config.MODEL}): " + "; ".join(parts) + "."


GLOSSARY = [
    ("xP (expected points)",
     "How many FPL points this model expects a player to score in a gameweek. It's an average over "
     "everything that could happen, so a 5.0 xP player might still blank or haul. In a double gameweek "
     "both matches are added together, and in a blank gameweek it's 0."),
    ("MLP (model: mlp)",
     "A multi-layer perceptron, the simplest kind of neural network. It takes "
     f"{len(FEATURES)} numbers about a player and his fixture, passes them through two layers (128 then "
     "64 units) and gives back one number: expected points. It learned how from every player and match "
     "since 2016-17."),
    ("Baseline (model: baseline)",
     "Each player's average points over his last 5 matches. No machine learning at all. It's the bar "
     "every other model has to clear to be worth using."),
    ("Component model (model: components)",
     "Instead of predicting points directly, it predicts each part separately: will he play, reach 60 "
     "minutes, score, assist, make saves, get bonus. It then adds those up with FPL's scoring rules, so "
     "you can see where the points come from. When a match has betting odds, its clean-sheet and "
     "goals-conceded numbers are moved halfway towards the market's, which made it more accurate in the "
     "two seasons tested."),
    ("Embedding model (model: embed)",
     "The MLP, plus a learned profile for every player and club. The player profile picks up habits "
     "that recent form doesn't show, and the club profile picks up things like playing style. New "
     "signings and promoted clubs share a generic profile until they've played enough matches."),
    ("Sequence model (model: sequence)",
     f"A small recurrent network (a GRU) that reads the last {SEQ_LEN} matches in order instead of "
     "averaging them. So scores of 2, 2, 12 look different to it from 5, 4, 3, even though both average 5."),
    ("LightGBM (model: gbm)",
     "Gradient-boosted decision trees, using the same inputs. It's the standard tool for data in tables, "
     "and it's here to compare against the neural networks."),
    ("xMins model (model: xmins)",
     "Predicts minutes first (none, a cameo of 1-59, or 60+), then how many points each of those is "
     "worth, and combines them. It also gives each player's expected minutes and chance of playing, "
     "which you'll see in the Players table."),
    ("Ensemble (model: ensemble)",
     "The average of the MLP, LightGBM and xMins forecasts. Different models make different mistakes, "
     "so the average is usually as good as the best of them, and steadier."),
    ("Distribution model (model: dist)",
     "A neural network that gives the chance of every possible score from -3 to 25 at once. Its xP is "
     "the average of those. It's there as a check on the simulations, which work out the same chances "
     "by playing matches out. On 2025-26 the simulations did better, so it isn't in the ensemble."),
    ("Log score / RPS",
     "Two ways to score a forecast that gives the chance of every possible score. Lower is better for "
     "both. The log score punishes a confident forecast that turns out wrong. RPS (ranked probability "
     "score) is gentler on near misses, so forecasting 7 when he scored 8 costs less than forecasting 2. "
     "Neither can be gamed: a forecaster does best by saying what it really believes."),
    ("SHAP",
     "A way to see which inputs a model relies on. For each forecast it splits the gap from the average "
     "forecast into a piece per input. Averaged over lots of players, it shows which inputs matter most. "
     "You'll find it for the LightGBM model under \"What goes with points?\"."),
    ("Monte Carlo (range, 10+, 2 or fewer)",
     "Playing each gameweek thousands of times on the computer to see the whole spread of outcomes, not "
     "just the average. Each run draws the goals in every match (from the betting odds or this model's "
     "club ratings), who plays, who scores and assists, clean sheets, bonus and cards. Over all the "
     "runs, each player averages his xP. **Range** is where he lands 8 times in 10, and **10+** and **2 or "
     "fewer** are how often he got there. For a whole team it also handles auto-subs and the "
     "vice-captain. It shows the risk, but it doesn't change the picks, which still go for the most xP."),
    ("Midweek factor",
     "When a club plays a cup or European match before a gameweek, each player's xP for that gameweek "
     "is adjusted for how much he played in it. Regular starters barely change either way. Squad "
     "players who didn't get on tend to score less than expected that weekend, and those who did play "
     "tend to score more. It's based on 2025-26 onwards, when the cup data starts, and it only applies "
     "to the next gameweek. " + _midweek_factors()),
    ("Penalty takers",
     "FPL lists each club's penalty order. The forecast keeps a note of it, and of what a change of taker "
     "would be worth. It isn't added to xP yet, because on 2025-26 it made almost no difference. "
     "`xpfpl scorecard` checks again with this season's results."),
    ("Paired comparison",
     "A way to compare two settings in a backtest with most of the luck taken out. At every deadline, "
     "the second setting takes over the first one's exact squad, bank and free transfers, and both are "
     "scored over the same few weeks. That's about five times more precise than two separate replays. "
     "It misses anything that builds up over a season, like team value, so those settings still get "
     "full replays."),
    ("FPL's own xP",
     "The expected points figure the official game shows, as it stood before each match. It's mostly "
     "recent form, so it's a yardstick rather than a real rival."),
    ("Features",
     "The inputs the model sees. Things like a player's average stats over his last 3, 5 and 10 matches, "
     "his per-90 rates over longer spells, his points at home or away, both clubs' goals and xG, how "
     "many goals the fixture is expected to have, how many managers are buying or selling him, where he "
     "ranks at his club by price and minutes, and his price, position and experience."),
    ("Training / validation",
     "Training is when the model learns from past matches. Validation tests it on a season it hasn't "
     "seen (2025-26), which is the best guide to how it'll do on new games. After that, it's retrained "
     "on every season so it knows the latest form."),
    ("Epoch / early stopping",
     "An epoch is one pass through all the training data. Early stopping ends training once the "
     "model stops getting better on unseen data, so it doesn't just memorise the past."),
    ("RMSE / MAE",
     "Two ways to measure how far forecasts are from what really happened, in points. MAE (mean "
     "absolute error) is the typical miss: an MAE of 1.8 means forecasts are about 1.8 points out on "
     "average. RMSE (root mean squared error) counts big misses more heavily. Lower is better for both."),
    ("Calibration",
     "Whether the numbers mean what they say. Of all the players given 3 xP, did they average 3 points? "
     "A model can put players in the right order and still be off on the numbers, which would make "
     "every xP gain in the app look bigger or smaller than it really is."),
    ("Captain test",
     "A simple real-world check: every gameweek, captain whoever this model rates highest and count "
     "what he scored. It's compared with perfect hindsight and with a typical starter, so you can see "
     "the edge in points."),
    ("Backtest",
     "Replaying a past season deadline by deadline, using only what was known at the time. It picks a "
     "squad, makes transfers, takes hits and scores each week for real. It's the only test of the whole "
     "app rather than just the forecasts, and it's how the settings get tuned."),
    ("Tuning",
     "`xpfpl tune` picks the settings in config.py by backtesting different values over several seasons "
     "and keeping whatever scores the most points. It's the difference between 'a 5-week horizon feels "
     "right' and 'a 5-week horizon scored best'."),
    ("In-sample",
     "Forecasting matches the model was trained on. Past xP in Gameweek Review is sometimes worked out "
     "this way, so it can look a bit more accurate than the model really is."),
    ("Injury scaling",
     "xP is scaled by the chance a player is available, so a 50% flag halves it. For the next gameweek "
     "that's FPL's flag, unless a press conference since FPL's last update says he's out (0%), a doubt "
     "(50%) or fit (100%). For later weeks it uses FPL's expected return date when there is one: 0% "
     "before it, then 75% after an injury or 100% after a ban. A loan player facing his parent club "
     "gets 0%. Otherwise the flag goes up 25 points a week. The Team News tab shows which rule each "
     "player got."),
    ("Optimiser",
     "Once every player has an xP, the optimiser searches every legal squad for the one with the most "
     "xP. It sticks to FPL's rules: the budget, 2 goalkeepers, 5 defenders, 5 midfielders and 3 "
     "forwards, no more than 3 from a club, a valid formation, and your free transfers and hits. It "
     "picks your transfers, XI, bench and captain."),
    ("Horizon",
     f"How many gameweeks ahead the optimiser plans. It's picked for you: {config.HORIZON} in a normal week, "
     f"1 on a Free Hit and {config.WILDCARD_HORIZON} on a Wildcard. A longer horizon stops it chasing one nice "
     "fixture. A shorter one reacts faster to form. Plan Ahead also tells you whether other horizons would make "
     "the same move."),
    ("Planning transfers",
     "With week-by-week planning on, the optimiser plans a squad for every gameweek of the horizon, "
     "saving free transfers and taking hits as the game does. You get a route like 'save this week, "
     "bring in Haaland next week'. Only this week's move is real. The rest gets re-planned next week "
     "with new forecasts."),
    ("Price change / team value",
     "Players go up or down £0.1m as managers buy and sell them, and form is a decent guide to which "
     f"way. With the price weight above zero (it's {config.PRICE_WEIGHT:g} now), the optimiser counts £1m "
     "of expected rise as that many points, so it leans towards players about to go up."),
    ("Discount",
     "Later weeks count for less, because forecasts further out are less reliable. Each week counts "
     f"{config.DISCOUNT} times as much as the week before, so two weeks ahead counts "
     f"{config.DISCOUNT ** 2:.2f} times as much as this week."),
    ("Bench weight",
     "Bench players only score if they come on as auto-subs, so bench xP only counts "
     f"{config.BENCH_WEIGHT:.0%}. That's why the optimiser goes for a cheap bench unless you're playing "
     "Bench Boost."),
    ("Free transfer value",
     (f"Saving a free transfer for next week counts as {config.FT_VALUE:g} points, so the optimiser only "
      "makes a transfer that gains more than that."
      if config.FT_VALUE_FLOOR >= config.FT_VALUE else
      f"Saving a free transfer for next week counts as up to {config.FT_VALUE:g} points, but never less than "
      f"{config.FT_VALUE_FLOOR:g}. If nothing else in your squad needs fixing, a saved transfer isn't worth "
      "much, so a smaller gain is enough to make the move.")),
    ("Transfer hit",
     f"Each transfer beyond your free ones costs {config.HIT_COST} points. 'Max transfer penalties' sets "
     "how many the optimiser may take."),
    ("xP gain vs no transfers",
     "How many more points the plan expects over the horizon than keeping your squad as it is, after "
     "any hits."),
    ("Chip gain / threshold",
     "Each chip gets a score: how many extra points it would add this week. The advice is to play it only "
     f"if that clears a bar (Triple Captain {config.TRIPLE_CAPTAIN_MIN_XP:g}, Bench Boost "
     f"{config.BENCH_BOOST_MIN_XP:g}, Free Hit {config.FREE_HIT_MIN_GAIN:g}, Wildcard "
     f"{config.WILDCARD_MIN_GAIN:g}) and no later week before it expires looks better. The bars were "
     "set by backtesting."),
    ("Selling price",
     "What you'd get for a player: what you paid, plus half of any rise (rounded down to £0.1m). Falls "
     "are passed on in full. The optimiser budgets with these, not today's prices."),
    ("Hindsight best XI",
     "In Gameweek Review: the best XI and captain you could have picked from your 15 if you'd known the "
     "points in advance. The gap is how many points selection alone cost you."),
    ("FDR (fixture difficulty)",
     "FPL's own rating of each fixture, from 1 (easy) to 5 (hard), shown in the fixture ticker. This "
     "model doesn't use it. It works out each fixture's expected goals from its own club ratings "
     "instead."),
    ("xP per £m",
     "Total xP over the horizon divided by price. Handy for finding cheap players who'll do a job."),
]


COLUMN_HELP = [
    ("MAE", "Mean absolute error: how far a typical forecast is from the points scored.",
     "Lower is better. It's the easiest one to read: the size of a typical miss."),
    ("RMSE", "Root mean squared error: like MAE, but big misses count for much more.",
     "Lower is better. The further it sits above MAE, the more a few big misses are adding to it."),
    ("All players", "Every player in every matchday squad, including those who never came on.",
     "Lots of these players never play, and they're easy to forecast, so this flatters every model. "
     "It's fine for comparing models with each other."),
    ("Players getting minutes", "Only players who've played in at least one of their last five matches.",
     "This is the one that matters when picking a team, because these are the players you'd actually "
     "consider."),
    ("R²", "How much of the week-to-week ups and downs in points the forecasts explain.",
     "Higher is better, but expect small numbers. Even a perfect model would only reach about 0.2, "
     "because most of a week's points come down to luck."),
    ("Rank corr", "How well the forecasts put players in the right order each gameweek (Spearman correlation).",
     "Higher is better. The optimiser only needs the order to be right, so this is the closest measure "
     "to what drives team selection."),
    ("Bias", "The average forecast minus the average points scored.",
     "Close to zero is best. Above zero means the model expects too much, and below zero means it "
     "expects too little."),
]


def _metric_row(head: pd.DataFrame, report: dict) -> None:
    primary, reference = _names(report)
    active = head[head["subset"] == "Players getting minutes"].set_index("model")
    close = next((e["share"] for e in report["errors"] if e["band"] == "within 1"), float("nan"))
    cap = pd.DataFrame(report["captain"])
    m = st.columns(4)
    m[0].metric("Typical miss (MAE)", f"{active.at[primary, 'mae']:.2f} pts",
                f"{active.at[primary, 'mae'] - active.at[reference, 'mae']:+.2f} vs baseline",
                delta_color="inverse", help="Players getting minutes. Lower is better.")
    m[1].metric("Big-miss score (RMSE)", f"{active.at[primary, 'rmse']:.2f} pts",
                f"{active.at[primary, 'rmse'] - active.at[reference, 'rmse']:+.2f} vs baseline",
                delta_color="inverse", help="Like the typical miss, but big misses on hauls and blanks count extra. Lower is better.")
    m[2].metric("Within 1 point", f"{close:.0%}",
                help="How often the forecast was within a point of what he scored.")
    if len(cap):
        m[3].metric("Captain pick", f"{cap[primary].mean():.2f} pts/GW",
                    f"{cap[primary].mean() - cap['typical'].mean():+.2f} vs a typical starter",
                    help="What the highest-xP player in the league scored, on average, each gameweek.")


def _calibration_chart(rows: list[dict]) -> alt.Chart:
    """Predicted vs actual: the dashed line is a perfect model, points below it are optimism."""
    df = pd.DataFrame(rows)
    df["low"] = df["actual"] - 1.96 * df["se"]
    df["high"] = df["actual"] + 1.96 * df["se"]
    hi = float(max(df["predicted"].max(), df["high"].max())) + 0.4
    axis = alt.Scale(domain=[0, hi], nice=False)
    perfect = alt.Chart(pd.DataFrame({"v": [0.0, hi]})).mark_line(
        color=MUTED, strokeDash=[4, 4], strokeWidth=2).encode(x="v:Q", y="v:Q")
    ci = alt.Chart(df).mark_rule(color=MLP_COLOUR, strokeWidth=2, opacity=0.35).encode(
        x=alt.X("predicted:Q", scale=axis), y=alt.Y("low:Q", scale=axis), y2="high:Q")
    line = alt.Chart(df).mark_line(color=MLP_COLOUR, strokeWidth=2, point=alt.OverlayMarkDef(
        color=MLP_COLOUR, size=64, filled=True)).encode(
        x=alt.X("predicted:Q", title="What this model predicted (xP)", scale=axis),
        y=alt.Y("actual:Q", title="What they really scored", scale=axis),
        tooltip=[alt.Tooltip("bin:N", title="xP band"), alt.Tooltip("predicted:Q", format=".2f"),
                 alt.Tooltip("actual:Q", title="actual", format=".2f"),
                 alt.Tooltip("n:Q", title="players", format=",")])
    return (perfect + ci + line).properties(height=260)


def _decile_chart(rows: list[dict], report: dict) -> alt.Chart:
    df = pd.DataFrame(rows)
    return alt.Chart(df).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("decile:O", title="Predicted xP: lowest tenth of players to highest",
                axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("model:N", sort=list(_names(report)),
                            scale=alt.Scale(paddingInner=0.2)),  # a gap between the paired bars
        y=alt.Y("actual:Q", title="Points they really scored (average)"),
        color=alt.Color("model:N", scale=_scale(report), title=None,
                        legend=alt.Legend(orient="top-left", direction="horizontal")),
        tooltip=[alt.Tooltip("model:N"), alt.Tooltip("decile:O", title="tenth"),
                 alt.Tooltip("predicted:Q", title="predicted", format=".2f"),
                 alt.Tooltip("actual:Q", title="actual", format=".2f")]).properties(height=260)


def _gameweek_chart(rows: list[dict], report: dict) -> alt.Chart:
    df = pd.DataFrame(rows)
    return alt.Chart(df).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=40, filled=True)).encode(
        x=alt.X("gw:O", title="Gameweek", axis=alt.Axis(values=list(range(1, 39, 4)))),
        y=alt.Y("mae:Q", title="Typical miss that week (MAE)", scale=alt.Scale(zero=False)),
        color=alt.Color("model:N", scale=_scale(report), title=None,
                        legend=alt.Legend(orient="top", direction="horizontal")),
        tooltip=[alt.Tooltip("model:N"), alt.Tooltip("gw:O", title="GW"),
                 alt.Tooltip("mae:Q", format=".2f"), alt.Tooltip("n:Q", title="players")]
    ).properties(height=260)


def _captain_chart(rows: list[dict], report: dict) -> alt.Chart:
    """One measure, four ways of choosing a captain: a single-series bar, labelled directly."""
    primary, reference = _names(report)
    cap = pd.DataFrame(rows)
    df = pd.DataFrame({
        "pick": ["Perfect hindsight", "This model's top pick", "The baseline's top pick",
                 "A typical starting player"],
        "points": [cap["best"].mean(), cap[primary].mean(), cap[reference].mean(), cap["typical"].mean()],
    })
    base = alt.Chart(df).encode(
        y=alt.Y("pick:N", title=None, sort=list(df["pick"]), axis=alt.Axis(labelLimit=200)),
        x=alt.X("points:Q", title="Average points scored by the captain, per gameweek"))
    bars = base.mark_bar(color=MLP_COLOUR, cornerRadiusTopRight=3, cornerRadiusBottomRight=3, height=22).encode(
        tooltip=[alt.Tooltip("pick:N", title=None), alt.Tooltip("points:Q", format=".2f")])
    labels = base.mark_text(align="left", dx=6, color="#4a4944").encode(text=alt.Text("points:Q", format=".2f"))
    return (bars + labels).properties(height=170)


def _error_chart(rows: list[dict]) -> alt.Chart:
    df = pd.DataFrame(rows)
    return alt.Chart(df).mark_bar(color=MLP_COLOUR, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("band:N", title="Points scored minus points predicted", sort=list(df["band"]),
                axis=alt.Axis(labelAngle=-40)),
        y=alt.Y("share:Q", title="Share of predictions", axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("band:N", title="miss"), alt.Tooltip("share:Q", format=".1%"),
                 alt.Tooltip("count:Q", title="players", format=",")]).properties(height=220)


def render_accuracy() -> None:
    st.subheader("How accurate are the models?")
    report = validate.load_report()
    if not report:
        st.info("There's no accuracy report yet. Click **Retrain** in the sidebar (or run `xpfpl validate`) "
                "to test the model on a season it hasn't seen.")
        return

    st.markdown(
        f"The models learned from **{report['trained_on']}** and were then tested on every match of "
        f"**{report['season']}**, which they hadn't seen. Below, their forecasts are checked against what "
        "really happened, next to a simple baseline: each player's average over his last five matches.")

    head = pd.DataFrame(report["headline"])
    _metric_row(head, report)

    comparison = _same_season_comparison(report)
    everyone = head
    if comparison and comparison.get("headline"):
        others = pd.DataFrame(comparison["headline"])
        others["model"] = others["model"].replace({"baseline": validate.REFERENCE})   # same model, two labels
        everyone = pd.concat([head, others[~others["model"].isin(head["model"])]], ignore_index=True)
    metrics = [m for m in ("mae", "rmse", "r2", "spearman") if m in everyone]
    table = everyone.pivot(index="model", columns="subset", values=metrics)
    table.columns = [f"{METRIC_LABELS.get(m, m.upper())}, {s.upper()}" for m, s in table.columns]
    accuracy_table = table.reset_index().rename(columns={"model": "MODEL"})
    sort_by = "RMSE, PLAYERS GETTING MINUTES"
    if sort_by in accuracy_table:
        accuracy_table = accuracy_table.sort_values(sort_by)
    accuracy_table["MODEL"] = accuracy_table["MODEL"].map(lambda name: MODEL_LABELS.get(name, name))
    st.dataframe(accuracy_table, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                for c in table.columns})
    primary, reference = _names(report)
    if len(everyone["model"].unique()) > len(head["model"].unique()):
        st.caption(f"Every model from the latest `xpfpl compare`, all tested on {report['season']}. The "
                   f"charts below compare the default model ({MODEL_LABELS.get(primary, primary)}) with "
                   "the baseline.")
    else:
        st.caption("Run `xpfpl compare` to add every other model to this table.")
    with st.expander("What these columns mean"):
        st.table(pd.DataFrame(COLUMN_HELP, columns=["COLUMN", "WHAT IT MEASURES", "HOW TO READ IT"]))
        st.markdown("MAE and RMSE are in **FPL points per player per match**, and lower is better. "
                    "The 'players getting minutes' columns are the ones that matter for picking a team.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Does 6 xP really mean six points?**")
        st.altair_chart(_calibration_chart(report["calibration"]), width="stretch")
        st.caption("Players grouped by their xP. If the blue line follows the dashed one, the numbers mean "
                   "what they say. If it drops below at the top end, the model expects too much from its "
                   "highest picks. The bars show the margin of error.")
    with c2:
        st.markdown("**Does it rank players effectively?**")
        st.altair_chart(_decile_chart(_pair(report["deciles"], report), report), width="stretch")
        st.caption("Players split into ten equal groups by xP, from lowest to highest. If each group scores "
                   "more than the one before, the model has them in the right order. The orange bars show "
                   "whether it does better than just using recent averages.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Is it steady all season, or only in the good weeks?**")
        st.altair_chart(_gameweek_chart(_pair(report["by_gameweek"], report), report), width="stretch")
        st.caption("The typical miss, week by week. A model that only works in quiet weeks would jump "
                   "up in the chaotic ones. Look for a steady line that stays below the baseline.")
    with c2:
        st.markdown("**The captain test**")
        st.altair_chart(_captain_chart(report["captain"], report), width="stretch")
        st.caption("Each gameweek, captain the highest-xP player in the league and see what he scored. "
                   "Nothing gets close to perfect hindsight, because football is too random. What matters "
                   "is the gap over a typical starter.")

    st.markdown("**How often is it close?**")
    st.altair_chart(_error_chart(report["errors"]), width="stretch")
    st.caption("Points scored minus the forecast, for players getting minutes. Most misses are small. The "
               "long tail on the right is the hauls nobody saw coming. When two players' xP are close, let "
               "team news and your own judgement decide.")

    _render_extras(report, comparison)

    pos = pd.DataFrame(report["by_position"])
    with st.expander("Performance by position"):
        position_table = pos.pivot(index="position", columns="model", values=["mae", "rmse", "bias"])
        position_table.columns = [f"{metric.upper()}, {MODEL_LABELS.get(model, model)}"
                      for metric, model in position_table.columns]
        st.dataframe(position_table.reset_index().rename(columns={"position": "POSITION"}),
                     hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f")
                                    for c in position_table.columns})
        st.caption(f"Report generated {report['generated'][:16].replace('T', ' ')} from "
                   f"{report['active_rows']:,} player-matches. Rebuild it with **Retrain** or "
                   "`xpfpl validate`. Bias is forecast minus actual, so above zero means it expected too much.")


METRIC_LABELS = {"mae": "MAE", "rmse": "RMSE", "r2": "R²", "spearman": "RANK CORR"}


def _same_season_comparison(report: dict) -> dict | None:
    """The latest `xpfpl compare`, if it scored the same held-out season as this report."""
    comparison = validate.load_comparison()
    return comparison if comparison and comparison.get("season") == report.get("season") else None


def _pair(rows: list[dict], report: dict) -> list[dict]:
    """Only the default model and the baseline: the charts compare those two."""
    keep = set(_names(report))
    return [r for r in rows if r.get("model") in keep]


def _render_extras(report: dict, comparison: dict | None = None) -> None:
    """The ceiling, forecasts made further ahead, and errors by what actually happened.

    Uses the latest `xpfpl compare` for the multi-model views when it covers the same season."""
    ceiling = report.get("ceiling") or (comparison or {}).get("ceiling")
    if ceiling:
        st.markdown("**How good could any model be?**")
        st.markdown(
            f"Even a *perfect* model, one that knew the true chances of everything, would still miss. "
            f"Simulating every match {ceiling['sims']} times, it would score an RMSE of about "
            f"**{ceiling['rmse_median']:.2f}** ({ceiling['rmse_p5']:.2f} to {ceiling['rmse_p95']:.2f}) and an R² "
            f"of **{ceiling['r2_median']:.3f}**. The gap between that and the table above is the room left to "
            "improve. The rest is luck.")
    horizons = pd.DataFrame((comparison or {}).get("horizons") or report.get("horizons") or [])
    if len(horizons):
        st.markdown("**How far ahead can it see?**")
        horizons["model"] = horizons["model"].map(lambda name: MODEL_LABELS.get(name, name))
        chart = alt.Chart(horizons).mark_line(point=True).encode(
            x=alt.X("horizon:O", title="Gameweeks ahead the forecast was made"),
            y=alt.Y("rmse:Q", title="RMSE (players getting minutes)", scale=alt.Scale(zero=False)),
            color=alt.Color("model:N", title=None),
            tooltip=["model", "horizon", alt.Tooltip("rmse:Q", format=".3f"),
                     alt.Tooltip("r2:Q", format=".3f")]).properties(height=220)
        st.altair_chart(chart, width="stretch")
        st.caption("The same matches, forecast 1, 2 and 3 gameweeks in advance. Forecasts get worse quickly, "
                   "which is why the optimiser counts later weeks for less.")
    groups = pd.DataFrame((comparison or {}).get("return_groups") or report.get("return_groups") or [])
    if len(groups):
        with st.expander("Errors by what actually happened"):
            groups["model"] = groups["model"].map(lambda name: MODEL_LABELS.get(name, name))
            group_table = groups.pivot(index="group", columns="model", values="rmse")
            st.dataframe(group_table.reset_index(), hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.3f")
                                        for c in group_table.columns})
            st.caption("RMSE split by what each player actually scored. Misses on players who didn't play "
                       "come from guessing minutes wrong. Misses on hauls come from not seeing the big scores "
                       "coming.")


def render_backtest() -> None:
    st.subheader("What would it have scored?")
    runs = backtest.load_results()
    if not runs:
        st.info("There's no season replay yet. Run `xpfpl backtest --season 2024-25` in the terminal. It "
                "takes a few minutes to replay a whole season week by week, picking the team using only "
                "what was known at each deadline.")
        return

    st.markdown(
        "Accuracy is one thing, but what counts is points. A backtest replays a past season from the "
        "first deadline to the last. Each week it forecasts using only matches already played, makes "
        "transfers, picks a captain, and then scores the week for real, with auto-subs and hits.")

    labels = {f"{r['settings']['season']} · {r['settings']['model']} · horizon "
              f"{r['settings']['horizon']} · discount {r['settings']['discount']:g}"
              f"{' · chips' if r['settings']['chips'] else ''}": r for r in runs}
    choice = st.selectbox("Replay", list(labels))
    run, gws = labels[choice], pd.DataFrame(labels[choice]["gameweeks"])
    s = run["summary"]

    m = st.columns(5)
    m[0].metric("Season total", f"{s['points']:.0f} pts")
    m[1].metric("Per gameweek", f"{s['points_per_gw']:.2f}")
    m[2].metric("Transfers", f"{s['transfers']}",
                f"-{s['hit_cost']} pts in hits" if s["hits"] else "no hits",
                delta_color="inverse" if s["hits"] else "off")
    m[3].metric("From the captain", f"{s['captain_points']:.0f} pts",
                help="The captain's own points. They count twice in the total (three times with Triple Captain).")
    m[4].metric("Left on the bench", f"{s['bench_points']:.0f} pts")

    gws["running"] = gws["points"].cumsum()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Points per gameweek**")
        base = alt.Chart(gws).encode(x=alt.X("gw:O", title="Gameweek",
                                             axis=alt.Axis(values=list(range(1, 39, 4)))))
        bars = base.mark_bar(color=MLP_COLOUR, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            y=alt.Y("points:Q", title="Points (after hits)"),
            tooltip=[alt.Tooltip("gw:O", title="GW"), alt.Tooltip("points:Q", format=".0f"),
                     alt.Tooltip("xp:Q", title="predicted", format=".2f"),
                     alt.Tooltip("captain_name:N", title="captain"),
                     alt.Tooltip("transfers:Q"), alt.Tooltip("chip:N")])
        mean = alt.Chart(pd.DataFrame({"v": [gws["points"].mean()]})).mark_rule(
            color=MUTED, strokeDash=[4, 4], strokeWidth=2).encode(
                y=alt.Y("v:Q", title="Season average"))
        st.altair_chart(bars + mean, width="stretch")
    with c2:
        st.markdown("**Running total**")
        line = alt.Chart(gws).mark_area(
            color=MLP_COLOUR, opacity=0.15, line={"color": MLP_COLOUR, "strokeWidth": 2}).encode(
            x=alt.X("gw:O", title="Gameweek", axis=alt.Axis(values=list(range(1, 39, 4)))),
            y=alt.Y("running:Q", title="Points so far"),
            tooltip=[alt.Tooltip("gw:O", title="GW"), alt.Tooltip("running:Q", title="total", format=".0f")])
        st.altair_chart(line, width="stretch")

    st.caption(f"It expected {s['xp']:.0f} points over the season and scored {s['points'] + s['hit_cost']:.0f} "
               f"before hits ({s['xp_error_per_gw']:+.2f} a gameweek). Old seasons don't have the injury news you'd "
               "have had before each deadline, so a real season should do a bit better. The total matters less "
               "than how different settings compare.")

    if len(runs) > 1:
        st.markdown("**All replays**")
        # Replays saved by older versions may not carry every column, so reindex rather than index.
        st.dataframe(pd.DataFrame([r["summary"] for r in runs]).reindex(columns=[
            "season", "model", "horizon", "discount", "ft_value", "max_hits", "plan_transfers",
            "chips", "gws", "points", "points_per_gw", "hits", "transfers"]).rename(columns={
                "season": "Season", "model": "Model", "horizon": "Horizon", "discount": "Discount",
                "ft_value": "FT value", "max_hits": "Max hits", "plan_transfers": "Plans ahead",
                "chips": "Chips", "gws": "GWs",
                "points": "Points", "points_per_gw": "Per GW", "hits": "Hits",
                "transfers": "Transfers"}).sort_values("Points", ascending=False),
            hide_index=True, width="stretch",
            column_config={"Per GW": st.column_config.NumberColumn(format=POINTS),
                           "Points": st.column_config.NumberColumn(format="%.0f")})
        st.caption("Compare like with like: same season, same model, one setting changed at a time. "
                   "`xpfpl backtest --sweep horizon=3,5,8` runs a batch and ranks them, and "
                   "`xpfpl tune` tries them all and picks the best.")

    st.dataframe(gws[["gw", "points", "gross", "hits", "transfers", "chip", "xp", "captain_name",
                      "captain_points", "bench_points", "autosubs", "squad_value", "bank"]].rename(columns={
        "gw": "GW", "points": "Net", "gross": "Scored", "hits": "Hits", "transfers": "Transfers",
        "chip": "Chip", "xp": "Predicted", "captain_name": "Captain", "captain_points": "Capt pts",
        "bench_points": "Bench", "autosubs": "Auto-subs", "squad_value": "Value £m", "bank": "Bank £m"}),
        hide_index=True, width="stretch", height=280,
        column_config={"Predicted": st.column_config.NumberColumn(format=POINTS),
                       "Value £m": st.column_config.NumberColumn(format="%.1f"),
                       "Bank £m": st.column_config.NumberColumn(format="%.1f")})


def render_models() -> None:
    """Every model that has been compared on the same held-out season."""
    report = validate.load_comparison()
    if not report:
        return
    st.subheader("Which model?")
    table = pd.DataFrame(report["models"])
    table["description"] = table["model"].map(models.DESCRIPTIONS).fillna(table["description"])
    table["model"] = table["model"].map(lambda name: MODEL_LABELS.get(name, name))
    st.markdown(
        f"Every model learned from the same seasons and was then tested on **{report['season']}**, which "
        f"none of them had seen ({report['rows']:,} player-matches, players getting minutes only). The "
        "default is set in `config.MODEL`, and `xpfpl compare` rebuilds this table.")
    columns = {"model": "MODEL", "description": "WHAT IT IS", "rmse": "RMSE", "mae": "MAE", "r2": "R²",
               "spearman": "Rank corr", "captain_pts_per_gw": "Captain pts/GW", "epochs": "Epochs",
               "seconds": "Train (s)"}
    shown = table[[c for c in columns if c in table]].rename(columns=columns)
    st.dataframe(shown.sort_values("RMSE"), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                for c in ("RMSE", "MAE", "R²", "Rank corr") if c in shown})
    st.caption("Differences of a few hundredths of a point are just noise. The captain column is a more "
               "down-to-earth test: what each model's top pick scored each week.")


def render_tuning() -> None:
    """What `xpfpl tune` chose, how much each setting was worth, and whether it held up on unseen seasons."""
    from xpfpl import robustness

    report = tune.load_report()
    if not report:
        st.info("The settings in config.py haven't been tuned on this machine yet. `xpfpl tune` replays "
                "whole seasons with different values and prints the settings to paste in.")
        return
    st.subheader("How the settings were chosen")
    trials = pd.DataFrame(report["trials"])
    st.markdown(
        f"The settings in config.py, like how many weeks to look ahead, what a saved free transfer is worth "
        f"and the chip bars, were tested by replaying **{', '.join(report['seasons'])}** with the "
        f"`{report['model']}` model, one group of settings at a time ({len(trials)} replays in all).")

    rows = []
    for stage, group in trials.groupby("stage", sort=False):
        best = group.loc[group["mean_points"].idxmax()]
        parameters = [c for c in group.columns if c in tune.CONFIG_NAMES and group[c].notna().any()]
        rows.append({"Stage": stage,
                     "Best in that search": ", ".join(f"{k}={best[k]}" for k in parameters),
                     "Points a season": best["mean_points"],
                     "Worth (best - worst)": group["mean_points"].max() - group["mean_points"].min()})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.0f")
                                for c in ("Points a season", "Worth (best - worst)")})
    st.caption("Take the last column with a pinch of salt. A replayed season can swing by about 84 points on "
               "luck alone (see \"Does it hold up?\" below), so a setting worth less than that might just be luck. "
               "A paired comparison (see the glossary) cuts that noise about five-fold for settings that pay off "
               "within a few weeks.")

    retune = robustness.latest_retune()
    if retune:
        table = pd.DataFrame([{"Settings": c["label"], "Points a season": c["mean_points"], "±": c["se"],
                               **{s: p for s, p in (c["points_per_season"] or {}).items()}}
                              for c in retune["confirmation"]])
        st.markdown(
            f"**Checked on seasons the search never saw.** A later, more careful search ({retune['replays']} "
            f"replays each, `{retune['model']}` model, tuned on {', '.join(retune['seasons'])}) was then tried on "
            f"**{', '.join(retune['confirm_seasons'])}** against today's settings:")
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.0f")
                                    for c in table.columns if c != "Settings"})
        st.caption("\"tuned\" is what that search picked, \"current config\" is what the app uses and "
                   "\"pre-tuning\" is the original guesses. They all finish within luck of each other, so config.py "
                   "was left alone. These settings matter much less than the forecasts. The few that clearly did "
                   "matter: valuing price rises, a near-zero bench weight, playing the chips, and not using the "
                   "Free Hit for a small gain.")


def render_robustness() -> None:
    """Six seasons, each predicted by a model trained only on the seasons before it (`xpfpl robustness`)."""
    from xpfpl import robustness

    s = robustness.site_summary(robustness.load_report())
    if not s:
        return
    st.subheader("Does it hold up?")
    seasons = s["seasons"]
    st.markdown(
        f"The accuracy above is for one season. `xpfpl robustness` repeats the test on **{len(seasons)} seasons** "
        f"({seasons[0]} to {seasons[-1]}). Each one is forecast by a model that only learned from the seasons "
        "before it, and then replayed week by week.")

    acc = pd.DataFrame(s["accuracy"])
    acc = acc[acc["model"].isin(["ensemble", "gbm", "mlp", "baseline", "fpl_xp"])]
    acc["model"] = acc["model"].map(lambda m: MODEL_LABELS.get(m, {"fpl_xp": "FPL's own xP"}.get(m, m)))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Forecast error each season** (RMSE, lower is better)")
        st.altair_chart(alt.Chart(acc).mark_line(point=True, strokeWidth=2).encode(
            x=alt.X("season:O", title=None), y=alt.Y("rmse:Q", title="RMSE", scale=alt.Scale(zero=False)),
            color=alt.Color("model:N", title=None, legend=alt.Legend(orient="bottom")),
            tooltip=["season", "model", alt.Tooltip("rmse:Q", format=".3f"), alt.Tooltip("spearman:Q", format=".3f")]),
            width="stretch")
    bt = s["backtest"]
    points = pd.DataFrame(bt["points"]).T if bt["points"] else pd.DataFrame()
    with c2:
        if len(points):
            st.markdown("**Points replaying each season**")
            long = points.reset_index(names="variant").melt(id_vars="variant", var_name="season", value_name="points")
            long = long[long["variant"].isin(["ensemble", "baseline", "oracle"])].replace(
                {"variant": {"ensemble": "This model", "baseline": "5-match average", "oracle": "Perfect foresight"}})
            st.altair_chart(alt.Chart(long.dropna()).mark_line(point=True, strokeWidth=2).encode(
                x=alt.X("season:O", title=None), y=alt.Y("points:Q", title="Points", scale=alt.Scale(zero=False)),
                color=alt.Color("variant:N", title=None, legend=alt.Legend(orient="bottom")),
                tooltip=["season", "variant", alt.Tooltip("points:Q", format=".0f")]), width="stretch")

    lines = []
    ens = next((r for r in s["spread"] if r["model"] == "ensemble"), None)
    if ens:
        lines.append(f"**Steady from season to season.** RMSE {ens['rmse_mean']:.3f} ± {ens['rmse_sd']:.3f} "
                     f"({ens['rmse_min']:.3f} to {ens['rmse_max']:.3f}).")
    if s["calibration"]:
        cal = s["calibration"]
        lines.append(f"**xP means what it says.** Over all seasons, points = {cal['intercept']:+.2f} + "
                     f"{cal['slope']:.2f} × xP. A perfect forecast would be 0 + 1.00 × xP.")
    if s["p_play"]:
        lines.append(f"**The chance of playing is well judged.** Brier score {s['p_play']['brier']:.3f} (lower is "
                     f"better), against {s['p_play']['brier_naive']:.3f} for just using how many of his last five "
                     "matches he played.")
    if s["seeds"]:
        same = pd.DataFrame(s["seeds"])["captain_same"].mean()
        lines.append(f"**The captain pick is often a coin toss.** Retrain the model from a different random start "
                     f"and its top captain only stays the same in {same:.0%} of weeks. The top options are that close.")
    gaps = {g["variant"]: g for g in bt["gaps"]}
    if "baseline" in gaps and bt.get("noise_sd"):
        b = gaps["baseline"]
        lines.append(f"**Worth having.** This model beat the 5-match average by {-b['gap_mean']:.0f} points a season "
                     f"in the replays, in {b['seasons_worse']} of {b['seasons']} seasons. But a replay can swing by "
                     f"about {bt['noise_sd']:.0f} points on luck alone, so smaller gaps, between models or between "
                     "settings, can't be told apart.")
    if s["leak_probe"] and all(p["leaking"] == 0 for p in s["leak_probe"]):
        lines.append("**No peeking at the future.** Rebuilding every input from only the matches before each "
                     "deadline gives the same numbers.")
    st.markdown("\n".join(f"- {line}" for line in lines))
    if len(points):
        with st.expander("Every replay variant"):
            table = points.copy()
            table["Mean"] = table.mean(axis=1)
            st.dataframe(table.sort_values("Mean", ascending=False), width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.0f") for c in table.columns})
            st.caption("Each season's points for the same model with different rules. 'oracle' knows every result "
                       "in advance (the ceiling), 'pre-tuning settings' uses the original guesses and 'chips on' "
                       "plays chips too.")


def _reliability_chart(rows: list[dict], title: str) -> alt.Chart:
    """Given chance vs how often it happened, with a 95% interval; the dashed line is perfect."""
    df = pd.DataFrame(rows)
    df["low"] = (df["actual"] - 1.96 * df["se"]).clip(lower=0)
    df["high"] = (df["actual"] + 1.96 * df["se"]).clip(upper=1)
    hi = float(max(df["predicted"].max(), df["high"].max())) * 1.05
    lo = float(min(df["predicted"].min(), df["low"].min())) * 0.95
    axis = alt.Scale(domain=[lo, hi], nice=False)
    perfect = alt.Chart(pd.DataFrame({"v": [lo, hi]})).mark_line(
        color=MUTED, strokeDash=[4, 4], strokeWidth=2).encode(x="v:Q", y="v:Q")
    ci = alt.Chart(df).mark_rule(color=MLP_COLOUR, strokeWidth=2, opacity=0.35).encode(
        x=alt.X("predicted:Q", scale=axis), y=alt.Y("low:Q", scale=axis), y2="high:Q")
    line = alt.Chart(df).mark_line(color=MLP_COLOUR, strokeWidth=2, point=alt.OverlayMarkDef(
        color=MLP_COLOUR, size=64, filled=True)).encode(
        x=alt.X("predicted:Q", title=f"Simulated chance of {title}", scale=axis, axis=alt.Axis(format="%")),
        y=alt.Y("actual:Q", title="How often it happened", scale=axis, axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("bin:N", title="Chance band"), alt.Tooltip("predicted:Q", format=".1%"),
                 alt.Tooltip("actual:Q", title="happened", format=".1%"),
                 alt.Tooltip("n:Q", title="players", format=",")])
    return (perfect + ci + line).properties(height=240)


def render_simulation() -> None:
    """The Monte Carlo (simulate.py): what it is, and whether its ranges held up on a held-out season."""
    st.subheader("What could happen?")
    st.markdown(
        "xP is an average. A player on 7.1 xP could be a steady 6-8, or he could be just as likely to get 2 "
        "as 15. That's what a captain pick, a Triple Captain or a close transfer comes down to. So every "
        f"forecast also plays the next few gameweeks **{config.SIM_RUNS:,} times**. That gives each player a "
        "likely **range** (where he lands 8 times in 10) and his chances of **10+** and of **2 or fewer**.\n\n"
        "Each simulated week starts by drawing the goals in every match, from the betting odds or this "
        "model's club ratings. Then for each player it draws whether he plays and for how long, his share of "
        "his team's goals and assists, clean sheets, saves and defensive contributions, and bonus and cards "
        "based on history. Teammates have good and bad days together, as they do in real life. Over all the "
        "simulations, each player averages his xP. For a whole team it also handles auto-subs and the "
        "vice-captain, so a team's average is usually a bit above its XI's xP.\n\n"
        "It doesn't change the picks. The team with the most expected points is the same either way, which "
        "is also what [Ramezani & Dinh (2026)](https://arxiv.org/abs/2505.02170) found. What it adds is how "
        "sure you can be. **Plan Ahead** shows your team's likely score, each captain option's odds, how "
        "often this week's transfer beats the alternatives, and how often Triple Captain or Bench Boost "
        "would clear its bar.")
    report = validate.load_report()
    sim = (report or {}).get("simulation")
    if not sim:
        st.info("Run `xpfpl train` (or `xpfpl validate`) to check the ranges against a season the model hasn't seen.")
        return
    st.markdown(f"**Were the ranges right?** Checked on {report['season']} with a model that hadn't seen it "
                f"({sim['rows']:,} player-matches, {sim['sims']} simulations each):")
    m = st.columns(3)
    m[0].metric("Scores inside the range", f"{sim['coverage_80']:.0%}",
                help="How often a player's real score landed inside his range. It should be about 80%. Less "
                     "would mean the ranges are too narrow.")
    m[1].metric("Club totals inside the range", f"{sim['club_coverage_80']:.0%}",
                help="The same check for each club's total in each match. It tests whether teammates do well "
                     "or badly together as much as they do in real life. Above 80% means the club ranges are a "
                     "bit too wide.")
    m[2].metric("Spread of points", f"{sim['spread']['simulated']:.1f} vs {sim['spread']['actual']:.1f}",
                help="How spread out points are (variance), simulated against real. Close means the "
                     "simulations are as unpredictable as real football.")
    c = st.columns(2)
    with c[0]:
        st.markdown("**Chance of 10+**")
        st.altair_chart(_reliability_chart(sim["haul"], "10+"), width="stretch")
    with c[1]:
        st.markdown("**Chance of 2 or fewer**")
        st.altair_chart(_reliability_chart(sim["blank"], "2 or fewer"), width="stretch")
    st.caption("Players grouped by the chance the simulations gave them (across), against how often it really "
               "happened (up). The dashed line is a perfect match, and the bars are the margin of error. The "
               "simulations are only as good as the xP behind them, so where the model expected too much from "
               "the top players that season, their chance of 10+ comes out too high as well.")
    _distribution_scores(report, sim)


def _distribution_scores(report: dict, sim: dict) -> None:
    """Log score and RPS of every forecast of the chance of each score (distribution.py)."""
    comparison = _same_season_comparison(report) or {}
    rows = comparison.get("distribution") or sim.get("distribution")
    if not rows:
        return
    st.markdown(
        "**Is the whole spread right?** These two scores check the chance given to *every* possible score, "
        "not just the average. Lower is better. The **log score** punishes a confident forecast that turns out "
        "wrong. The **RPS** is gentler on near misses, so forecasting 7 when he scored 8 beats forecasting 2. "
        "The benchmark is what you'd guess with no model: how past players in the same position and similar "
        "form went on to score. **Distribution** is a neural network that forecasts the chances directly "
        "instead of simulating matches.")
    table = pd.DataFrame(rows)
    table["model"] = table["model"].map(lambda name: MODEL_LABELS.get(name, name))
    st.dataframe(table.rename(columns={"model": "Forecast", "log_score": "Log score", "rps": "RPS",
                                       "rows": "Player-matches"}),
                 hide_index=True, width="stretch",
                 column_config={"Log score": st.column_config.NumberColumn(format="%.3f"),
                                "RPS": st.column_config.NumberColumn(format="%.3f"),
                                "Player-matches": st.column_config.NumberColumn(format="localized")})
    st.caption(f"Players getting minutes in {report['season']}, scores from {distribution.LOW} to "
               f"{distribution.HIGH} (anything higher counts as {distribution.HIGH}). `xpfpl compare` adds the "
               "Distribution row.")


POSITION_ORDER = list(eda.POSITIONS.values())


def _raincloud(row: dict) -> alt.Chart:
    """One position's points per appearance: the share at each score (the cloud), the middle
    50% and 90% (the box) and single scores (the rain)."""
    scale = alt.Scale(domain=[-3.5, 20.5], nice=False)
    title = "Points in a match (20+ in the last bar)"
    cloud = alt.Chart(pd.DataFrame(row["histogram"])).mark_bar(color=MLP_COLOUR, size=9).encode(
        x=alt.X("points:Q", scale=scale, axis=None),
        y=alt.Y("share:Q", title="Share", axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("points:Q", title="Points"), alt.Tooltip("share:Q", title="Share", format=".1%")]
    ).properties(height=130)
    box = alt.Chart(pd.DataFrame([row]))
    whisker = box.mark_rule(color=MUTED, strokeWidth=2).encode(
        x=alt.X("p5:Q", scale=scale), x2="p95:Q", y=alt.value(12))
    middle = box.mark_bar(color=MLP_COLOUR, opacity=0.35, size=14).encode(
        x=alt.X("p25:Q", scale=scale), x2="p75:Q", y=alt.value(12))
    median = box.mark_tick(color=MLP_COLOUR, thickness=3, size=18).encode(
        x=alt.X("p50:Q", scale=scale), y=alt.value(12))
    rain = alt.Chart(pd.DataFrame({"points": row["sample"]})).transform_calculate(
        jitter="random()").mark_circle(color=MLP_COLOUR, size=14, opacity=0.35).encode(
        x=alt.X("points:Q", scale=scale, title=title),
        y=alt.Y("jitter:Q", axis=None, scale=alt.Scale(domain=[-1.6, 1.1])))
    return alt.vconcat(cloud, (rain + whisker + middle + median).properties(height=70), spacing=2)


def _bar_chart(df: pd.DataFrame, value: str, title: str, signed: bool) -> alt.Chart:
    """Horizontal bars, biggest at the top; blue where more of the feature goes with more points."""
    order = df.sort_values(value, key=abs, ascending=False)["label"].tolist()
    sign = df["rho"] if signed else df["direction"]
    df = df.assign(way=["More of it, more points" if v >= 0 else "More of it, fewer points" for v in sign])
    return alt.Chart(df).mark_bar().encode(
        x=alt.X(f"{value}:Q", title=title),
        y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)),
        color=alt.Color("way:N", title=None, legend=alt.Legend(orient="bottom"),
                        scale=alt.Scale(domain=["More of it, more points", "More of it, fewer points"],
                                        range=[MLP_COLOUR, BASE_COLOUR])),
        tooltip=[alt.Tooltip("label:N", title="Feature"), alt.Tooltip("feature:N", title="Column"),
                 alt.Tooltip(f"{value}:Q", title=title, format=".3f")],
    ).properties(height=28 * len(df))


def render_eda() -> None:
    """What goes with points, by position (eda.py): correlations, the spread of scores, SHAP."""
    st.subheader("What goes with points?")
    report = eda.load()
    if not report:
        st.info("Run `xpfpl eda` (or `xpfpl train`) to build these figures.")
        return
    st.markdown(
        f"Everything here is what was known **before** each match, compared with the points from that match. "
        f"That's what the models see. (Comparing a week's stats with the same week's points would just show "
        f"that goals score points, which is no help before the deadline.) Seasons {', '.join(report['seasons'])}, "
        f"players getting minutes ({report['rows']:,} player-matches).")
    pos = st.segmented_control("Position", POSITION_ORDER, default="MID", key="eda_position") or "MID"
    spread = {r["position"]: r for r in report["spread"]}
    if pos in spread:
        r = spread[pos]
        st.markdown(f"**How {pos} points are spread.** The average appearance scores {r['mean']:.2f}. Half "
                    f"of all scores are between {r['p25']:.0f} and {r['p75']:.0f}, {r['share_2_or_fewer']:.0%} are "
                    f"2 or fewer and {r['share_10_plus']:.1%} are 10+.")
        st.altair_chart(_raincloud(r), width="stretch")
        st.caption("The bars show how often each score happens. Underneath, the box covers the middle half of "
                   "scores, the line covers 90% of them, the tick is the median and the dots are a sample of "
                   "real scores. Most appearances score 1 or 2. The rare hauls pull the average up, which is "
                   "why xP is usually higher than a typical score.")
    c = st.columns(2)
    with c[0]:
        st.markdown(f"**Linked with points ({pos})**")
        corr = pd.DataFrame([r for r in report["correlations"] if r["position"] == pos])
        if len(corr):
            st.altair_chart(_bar_chart(corr, "rho", "Rank correlation with points", signed=True), width="stretch")
        st.caption("How closely each input goes with the points scored (Spearman rank correlation). Many of "
                   "these are near-copies of each other, like the 5- and 10-match averages of the same stat, "
                   "so the list repeats itself.")
    with c[1]:
        st.markdown(f"**What moves this model's forecast ({pos})**")
        shap = pd.DataFrame([r for r in report["shap"] if r["position"] == pos])
        if len(shap):
            st.altair_chart(_bar_chart(shap, "mean_abs", "Average effect on xP (points)", signed=False),
                            width="stretch")
            st.caption("How much each input moves a player's xP in the LightGBM model, on average (SHAP). "
                       "Unlike the correlations, an input that just repeats another one scores low here.")
        else:
            st.info("Needs a trained LightGBM model (`xpfpl train` with LightGBM installed).")


def _flow_diagram() -> str:
    """The system from data to team as Graphviz DOT: the same boxes as the website's flow diagram
    (web/src/components/Flow.tsx). Filled boxes with dark text read the same in light and dark mode."""
    members = (["Neural network\n(PyTorch MLP)", "Gradient boosting\n(LightGBM)", "Minutes model\n(PyTorch)"]
               if config.MODEL == "ensemble" else [config.MODEL])
    stages = [
        ("Data", "#d6efe5", ["FPL API\n(this season)", "Past seasons\n(since 2016-17)", "Betting odds\n(Polymarket)",
                             "Cups and Europe"]),
        ("Features", "#f4f3ef", ["Minutes and role", "Underlying numbers\n(form, xG/xA per 90)",
                                 "Fixture\n(club ratings, market goals)", "Crowd\n(transfers, ownership)"]),
        ("Models", "#dbe8f8", members),
        ("Adjust", "#f4f3ef", ["Team news\n(flags, return dates, press)", "Midweek factor",
                                "Ruled out\n(scorer odds <= 6%)"]),
        ("xP", "#2a78d6", [f"xP per player\nnext {config.HORIZON} GWs"]),
        ("Use", "#f4f3ef", ["Monte Carlo\n(ranges, captain and chip odds)", "Optimiser\n(squad, transfers, XI, captain, chips)"]),
        ("Out", "#fbe1d6", ["Recommendation\nand This Model's Team", "Scorecard\n(forecasts scored after the GW)"]),
    ]
    dot_text = lambda text: text.replace("\n", "\\n")   # noqa: E731  (a line break inside a DOT label)
    lines = ["digraph {", "rankdir=TB; nodesep=0.25; ranksep=0.35; bgcolor=transparent;",
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#c3c2b7", '
             'fontcolor="#0b0b0b"];', 'edge [color="#898781", arrowsize=0.6];']
    for i, (name, fill, nodes) in enumerate(stages):
        font = "#ffffff" if name == "xP" else "#0b0b0b"
        ids = [f"s{i}n{j}" for j in range(len(nodes))]
        lines.append("{ rank=same; " + " ".join(
            f'{n} [label="{dot_text(label)}", fillcolor="{fill}", fontcolor="{font}"];' for n, label in zip(ids, nodes)) + " }")
        if i:
            prev = [f"s{i - 1}n{j}" for j in range(len(stages[i - 1][2]))]
            # Every box of a stage joins at a point, which fans out to the next stage: fewer lines than all-to-all.
            lines.append(f"j{i} [shape=point, width=0.06, color=\"#898781\"];")
            lines.extend(f"{p} -> j{i} [arrowhead=none];" for p in prev)
            lines.extend(f"j{i} -> {n};" for n in ids)
    lines.append('s6n1 -> s2n0 [style=dashed, constraint=false, label=" picks the model", fontname="Helvetica", '
                 'fontsize=9, fontcolor="#898781"];')
    lines.append("}")
    return "\n".join(lines)


def render() -> None:
    st.header("How xP-FPL works")
    st.markdown(
        "Every gameweek it forecasts points for every player, then finds the best squad, XI and captain "
        "within FPL's rules. There are four steps:")
    c = st.columns(4)
    steps = [
        ("1. Data", "Past seasons come from the vaastav archive and this season from the FPL API. "
                    "**Fetch match data** brings it up to date."),
        ("2. Features", f"For each player and fixture it works out his recent form (averages over the last "
                        f"{', '.join(map(str, WINDOWS))} matches), how strong both clubs are, home or away, his "
                        "price and his position."),
        ("3. Predict", f"A model turns those numbers into expected points (xP) for each fixture. The default "
                       f"is `{config.MODEL}`, one of {len(models.NAMES)} you can train and compare. **Retrain** "
                       "updates it with the latest data."),
        ("4. Decide", "An optimiser picks the transfers, XI, bench, captain and chips with the most xP over "
                      "the next few gameweeks. By default it keeps one squad for those weeks. You can plan "
                      "transfers week by week instead, but that scored fewer points in replays of past seasons."),
    ]
    for slot, (title, body) in zip(c, steps):
        with slot.container(border=True):
            st.markdown(f"**{title}**  \n{body}")
    with st.expander("How it all fits together (the same diagram is on the website's About page)"):
        st.graphviz_chart(_flow_diagram(), width="stretch")

    st.subheader("Weekly routine")
    st.markdown(
        "1. When the sidebar says the gameweek is **done** (FPL has checked its data, usually a few hours "
        "after the last match), click **Fetch match data**, **Fetch betting odds**, then **Retrain**. It "
        "takes a few minutes.\n"
        "2. **Gameweek Review**: see how the week went and where the forecasts were wrong.\n"
        "3. Before the deadline, click **Refresh live FPL data** for the latest prices and injury news, "
        "then check **Team News**, **Players & Fixtures** and **Markets**.\n"
        "4. **Plan Ahead**: if you've turned on a chip, set it first. Put any injury or rotation worries in "
        "**Never pick**, then click **Update plan**. Under **Is the plan the right call?** you can see how it "
        "compares with the best alternative, and **Switch to** if you prefer that one. If you've already made "
        "a transfer yourself, put it in Always pick and Never pick. When you're happy, change the captain "
        "if you like and click **Save as my GW team**. You can save again any time.\n"
        "5. **My Team** shows how your saved team is likely to do this week and over the next few. Until you "
        "save one, it shows last week's team. After the deadline it shows the team you have in FPL until the "
        "gameweek finishes. On the website your players stay hidden before the deadline unless someone types "
        "your **Website secret word**.\n"
        "6. Make the moves on the FPL site. The app can't make transfers for you.\n\n"
        "**Fetch match data** and **Refresh live FPL data** do different jobs. Fetch downloads finished "
        "matches for the model to learn from, so you need to retrain afterwards. Refresh just gets the "
        "things that change day to day, like prices, injury news and your team. It doesn't save anything "
        "and you don't need to retrain.")

    render_accuracy()
    render_models()
    render_backtest()
    render_robustness()
    render_simulation()
    render_eda()
    render_tuning()

    st.subheader("Glossary")
    search = st.text_input("Search", placeholder="e.g. mlp, horizon, hit")
    for term, text in GLOSSARY:
        if not search or search.lower() in (term + text).lower():
            with st.expander(term):
                st.write(text)

    st.subheader("Known limitations")
    st.markdown(
        "- FPL doesn't show chips you've turned on or transfers you've made until the deadline, so set the "
        "chip yourself.\n"
        "- Later weeks of the plan are just a rough route. They use today's forecasts and get re-planned "
        "every week.\n"
        "- Your free transfers are worked out from your season so far. Change the number if it looks wrong.\n"
        "- Team news comes from FPL's injury flags and return dates and one site's press-conference "
        "summaries. Predicted line-ups aren't used. The press-conference rule hasn't been tested yet, "
        "because there's no history before 2026-27, so `xpfpl scorecard` checks it as the season goes.\n"
        "- Price changes are guessed from form and transfers, not from FPL's own progress figures. The "
        "Prices tab shows those, and they're being saved for later. Treat price changes as a tie-breaker.\n"
        "- Blank and double gameweeks are handled and have been tested on past seasons, but not yet live "
        "this season.")
