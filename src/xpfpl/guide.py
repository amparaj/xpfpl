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
     "This model's prediction of how many FPL points a player will score in a gameweek. It's an "
     "average over many possible outcomes, so a 5.0 xP player might blank or haul. Double gameweeks "
     "add both fixtures; blank gameweeks are 0."),
    ("MLP (model: mlp)",
     "Multi-layer perceptron, the simplest kind of neural network. It takes "
     f"{len(FEATURES)} numbers about a player and fixture and passes them through two layers of learned "
     "weights (128 then 64 units) to produce one number: expected points. It learns those weights "
     "from every player-match since 2016-17."),
    ("Baseline (model: baseline)",
     "Each player's average points over their last 5 matches, with no machine learning. It is the "
     "yardstick: any model is only worth using because it beats this."),
    ("Component model (model: components)",
     "Instead of predicting one number directly, it predicts scoring components separately: whether "
     "a player will appear, reach 60 minutes, score goals, provide assists, make saves or earn bonus "
     "points. It then combines those estimates using FPL's scoring rules, making the expected-points "
     "forecast easier to interpret. Where a match has betting odds, its clean-sheet and goals-conceded "
     "estimates are moved halfway to the market's (config.MARKET_DEFENCE_WEIGHT), which cut its error "
     "on the two seasons tested."),
    ("Embedding model (model: embed)",
    "The MLP plus a learned vector for every player and club (`nn.Embedding`). The player vector lets "
    "this model represent persistent player-specific tendencies beyond recent form; the club vector "
    "does the same for club-specific context such as playing style and typical team strength. New "
    "signings and promoted clubs share a catch-all vector until they have enough matches."),
    ("Sequence model (model: sequence)",
     f"A GRU (a small recurrent network) that reads the last {SEQ_LEN} matches in order rather than "
     "averaging them, so 2-2-12 and 5-4-3 look different to it even though both average 5."),
    ("LightGBM (model: gbm)",
     "Gradient-boosted decision trees on the same features - the standard tool for table-shaped "
        "data, included as an additional model for comparison with the neural-network models."),
    ("xMins model (model: xmins)",
     "Predicts minutes first - no minutes, a cameo (1-59) or 60+ - and then the points each of those "
     "is worth, so its xP is P(cameo) x cameo points + P(60+) x full-game points. It also gives each "
     "player's expected minutes and chance of playing, shown in the Players table."),
    ("Ensemble (model: ensemble)",
     "The average of the MLP, LightGBM and xMins predictions. Different models make different "
     "mistakes, so the average is usually as good as the best of them and steadier."),
    ("Distribution model (model: dist)",
     "A PyTorch network that forecasts the chance of every score from -3 to 25 at once (a softmax over "
     "the scores), trained with cross-entropy, i.e. the log score. Its xP is the average of those "
     "chances. It's the benchmark for the Monte Carlo, which builds the same chances by simulating "
     "matches; on 2025-26 the simulation scored better, so it isn't in the ensemble."),
    ("Log score / RPS",
     "Two scores for a forecast of the chance of every score, lower is better. Log score: minus the log "
     "of the chance given to what happened, so a confident miss costs a lot. RPS (ranked probability "
     "score): the squared gaps between the forecast's and the result's running totals over every "
     "score, so a near miss (7 when 8 happened) costs less than a far one. Both are 'proper': a "
     "forecaster does best by saying what it really believes."),
    ("SHAP",
     "How far each input moves one forecast away from the average forecast; the pieces add up to the "
     "forecast. Averaged (ignoring the sign) over many players, it ranks which inputs the model leans on. "
     "Shown for the LightGBM model under \"What goes with points?\"."),
    ("Monte Carlo (range, 10+, 2 or fewer)",
     "Playing each gameweek thousands of times on the computer to see what could happen, not just "
     "the average. Each simulated week draws the goals in every fixture (from the betting odds or our "
     "club ratings), who plays (each club's line-up drawn as a whole, so it fields as many players as "
     "their chances add up to), who scores and assists, clean sheets, bonus and cards, with every "
     "player's average matched to his xP. 'Range' is the middle 80% of his simulated scores; '10+' and "
     "'2 or fewer' are how often he got there. For a team it plays the auto-subs and the vice-captain "
     "too. It shows the risk; it doesn't change the picks, which still maximise xP."),
    ("Midweek factor",
     "When a club plays a cup or European match before a gameweek, each of its players' xP for that "
     "gameweek is multiplied by a factor for his own role in it, once the match has been played. "
     "Regular starters (60+ minutes a match lately) barely move, rested or not; squad players who "
     "weren't used score less than this model expects that weekend, and those who played score more. "
     "Fitted on 2025-26 onwards, where the cup and European data starts, and only for the next "
     "gameweek: later weeks show the midweek matches but aren't adjusted. " + _midweek_factors()),
    ("Penalty takers",
     "FPL lists each club's penalty order. The forecast records it (pen_order) and what a change of "
     "taker would be worth (pen_xp: a new first choice gains his club's penalties, a player who took "
     "them lately but no longer does loses his). It isn't added to xP yet (config.PENALTY_WEIGHT is 0): "
     "on 2025-26 it explained almost none of the error, and `xpfpl scorecard` reports the weight this "
     "season's results support."),
    ("Paired comparison",
     "A way to compare two settings in the backtest without most of the luck: `xpfpl backtest "
     "--paired key=value`. The second setting takes over the first one's exact squad, bank and free "
     "transfers at every deadline for a few weeks and is scored over the same weeks. About five times "
     "more precise than two full replays, but blind to what builds up over a season (price rises), "
     "which still needs full replays. `xpfpl tune` judges the horizon, discount, bench weight and chip "
     "thresholds this way (`--paired-weeks`)."),
    ("FPL's own xP",
     "The expected-points figure the official game shows for each player, taken as it stood before "
     "each match. It is essentially recent form, so it is a yardstick, not a rival model."),
    ("Features",
     "The inputs this model sees. Here: averages of a player's recent stats (last 3, 5 and 10 "
     "matches) and per-90 rates over the last 20 and 38; points at the same venue; team and opponent "
     "goals and xG; the fixture's expected goals from fitted team attack/defence ratings; the crowd's "
     "net transfers and ownership; where the player ranks at his club by price and minutes; and home "
     "or away, price, position and experience."),
    ("Training / validation",
     "Training is when this model adjusts its weights to fit past matches. Validation checks it on a "
     "season it never saw (2025-26), which is the best test of how it will do on new games. Once "
     "that's checked, the saved model is refitted on all seasons so it knows the latest form."),
    ("Epoch / early stopping",
     "One epoch is one pass through all the training data. Early stopping ends training when the "
     "validation score stops improving, so this model doesn't memorise the past (overfitting)."),
    ("RMSE / MAE",
     "Accuracy scores in points. MAE (mean absolute error) is the typical miss: MAE 1.8 means "
     "predictions are about 1.8 points off on average. RMSE (root mean squared error) punishes big "
     "misses more than MAE. Lower is better for both."),
    ("Calibration",
     "Whether the numbers mean what they say: of all the players this model called 3 xP, did they "
     "average three points? A model can rank players well and still be badly calibrated, which "
     "would make every xP gain in the app look bigger than it is."),
    ("Captain test",
     "A football-sized way of scoring this model: each gameweek, captain whoever this model rates "
     "highest in the league and count what they scored. Compared with perfect hindsight and with a "
     "typical starting player, so you can see the edge in points rather than in decimals."),
    ("Backtest",
     "Replaying a past season deadline by deadline, using only the data that existed at the time: "
    "picking a squad, making transfers, applying transfer penalties and scoring each week for real. It is the only "
     "test that measures the whole app rather than this model alone, and what the horizon, discount "
     "and chip thresholds get tuned with (`xpfpl tune`)."),
    ("Tuning",
    "`xpfpl tune` sets the tuning parameters in config.py by backtesting candidate values over several "
    "seasons and keeping whatever scores most points, one group of parameters at a time (settings that pay "
    "off within a few weeks are compared in pairs; see Paired comparison). It's the "
     "difference between 'a 5-gameweek horizon feels right' and 'a 5-gameweek horizon scored best'."),
    ("In-sample",
     "Predicting matches this model was trained on. Past-gameweek xP in the review tab is in-sample, "
     "so it looks a little more accurate than this model really is on future games."),
    ("Injury scaling",
     "xP is multiplied by the chance the player is available (a 50% flag halves xP). Next gameweek: "
     "FPL's chance-of-playing flag, unless a press conference given after FPL's last update says OUT (0), "
     "DOUBT (50%) or IN (100%). Later weeks: FPL's return date where it gives one (0 before it; 75% from it "
     "after an injury, 100% after a ban), 0 in a gameweek FPL lists as a known absence (a loanee against "
     "his parent club), else the flag recovering 25 points a gameweek. The Team News tab shows which rule "
     "set each player's chance."),
    ("Optimiser",
     "After predicting xP, an integer linear program (the PuLP library with the CBC solver) searches "
     "every legal squad for the highest total xP: £ budget, 2 GKP / 5 DEF / 5 MID / 3 FWD, max 3 per "
    "club, valid formations, free transfers and transfer penalties. It picks the transfers, XI, bench and captain."),
    ("Horizon",
     f"How many gameweeks ahead the optimiser plans for (default {config.HORIZON}). Longer horizons avoid "
     "chasing one good fixture; shorter ones react faster to form."),
    ("Planning transfers",
     "With week-by-week planning on, the optimiser chooses a squad for every gameweek in the "
    "horizon, banking free transfers and applying transfer penalties exactly as the game does. What you get "
     "is a route - 'roll this week, take Haaland next' - of which only this week's move is acted "
     "on; the rest is re-planned next week from fresh predictions."),
    ("Price change / team value",
     "Players rise or fall £0.1m as managers buy and sell them, and form is a decent predictor of "
     f"which way. With a price weight above zero (now {config.PRICE_WEIGHT:g}) the optimiser treats £1m "
     "of expected value as worth that many points, breaking ties towards a player about to rise."),
    ("Discount",
     f"Later weeks count for less because predictions further out are less certain. Each week ahead is "
     f"worth {config.DISCOUNT} times the one before, so GW+2 counts {config.DISCOUNT ** 2:.2f} as much as this week."),
    ("Bench weight",
     f"Bench points only count through auto-subs, so bench xP is valued at {config.BENCH_WEIGHT:.0%}. "
     "That's why the optimiser prefers cheap benches unless Bench Boost is active."),
    ("Free transfer value",
     (f"Rolling an unused free transfer is treated as worth {config.FT_VALUE} xP, so the optimiser only "
      "makes a transfer if it gains more than that."
      if config.FT_VALUE_FLOOR >= config.FT_VALUE else
      f"Rolling an unused free transfer is worth up to {config.FT_VALUE:g} xP: what one more free transfer would "
      f"add this week, but at least {config.FT_VALUE_FLOOR:g} (something may break before next week). If nothing "
      "else in your squad needs fixing, a banked transfer buys little, so a smaller gain is enough to make the move.")),
    ("Transfer penalty",
     f"Each transfer beyond your free ones costs {config.HIT_COST} points. 'Max transfer penalties' caps how many the "
     "optimiser may take."),
    ("xP gain vs no transfers",
     "Expected points of the recommended plan minus keeping your squad unchanged, over the horizon, "
    "after transfer penalties."),
    ("Chip gain / threshold",
     "Each chip gets a score: extra xP from playing it this week. It's recommended only if that beats "
     f"a threshold (Triple Captain {config.TRIPLE_CAPTAIN_MIN_XP:g}, Bench Boost {config.BENCH_BOOST_MIN_XP:g}, "
     f"Free Hit +{config.FREE_HIT_MIN_GAIN:g}, Wildcard +{config.WILDCARD_MIN_GAIN:g}) and no later week in the "
     "same chip window looks better. The thresholds come from `xpfpl tune`."),
    ("Selling price",
     "What you'd get for a player: purchase price plus half of any rise (rounded down to £0.1m). "
     "Falls are passed on in full. The optimiser budgets with these, not current prices."),
    ("Hindsight best XI",
     "In the review tab: the best XI and captain you could have picked from the same 15 players if "
     "you'd known the actual points. The gap is the points left on the table from selection alone."),
    ("FDR (fixture difficulty)",
     "FPL's own 1 (easy) to 5 (hard) rating per fixture, shown in the fixture ticker. This model "
     "doesn't use it; it uses team goals and xG, and each fixture's expected goals from fitted "
     "attack/defence ratings, instead."),
    ("xP per £m",
     "Total xP over the horizon divided by price. It's a value measure for finding cheap enablers."),
]


COLUMN_HELP = [
    ("MAE", "Mean absolute error: how far a typical prediction is from the points scored.",
    "Lower is better. This is the clearest measure of this model's typical prediction error."),
    ("RMSE", "Root mean squared error: the same miss, but big misses are punished far more.",
    "Lower is better. A larger gap above MAE indicates that unusually large errors have a greater "
    "effect on the result."),
    ("All players", "Every player in every matchday squad, including the ones who never came on.",
    "This includes many players with little or no match involvement. It is useful for comparing "
    "models on the same complete set of player-match records, but can make accuracy appear stronger."),
    ("Players getting minutes", "Only players who appeared in at least one of their previous five matches.",
    "This is the more relevant measure for player selection because it focuses on players with a "
    "recent record of playing. Lower error indicates more reliable expected-points estimates."),
    ("R²", "The share of the week-to-week variation in points that the predictions explain.",
    "Higher is better, but expect small numbers: even a simulated perfect model only reaches about "
    "0.2 for players getting minutes. Most of a week's points are luck."),
    ("Rank corr", "Spearman correlation between predicted and actual points within each gameweek, averaged.",
    "Higher is better. The optimiser only needs the order of the players to be right, so this is "
    "the measure closest to what drives the team selection."),
    ("Bias", "The average of (prediction - points scored) across the rows.",
    "Near zero is preferable. A positive bias means this model tends to overestimate points; a "
    "negative bias means it tends to underestimate them."),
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
                delta_color="inverse", help="Hauls and blanks weigh heaviest here. Lower is better.")
    m[2].metric("Within 1 point", f"{close:.0%}",
                help="Share of predictions that landed within a point of the real score.")
    if len(cap):
        m[3].metric("Captain pick", f"{cap[primary].mean():.2f} pts/GW",
                    f"{cap[primary].mean() - cap['typical'].mean():+.2f} vs a typical starter",
                    help="Points scored by the highest-xP player in the league each gameweek.")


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
        st.info("No accuracy report yet. Click **Retrain** in the sidebar (or run `xpfpl validate`) "
                "to score this model on a season it has never seen.")
        return

    st.markdown(
        f"The models were trained on **{report['trained_on']}** and then evaluated on every match of "
        f"**{report['season']}**, a season not used for training. The results compare their predictions "
        "with what really happened and include a no-machine-learning baseline based on each player's "
        "average over their last five matches.")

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
        st.caption(f"Every model from the latest `xpfpl compare`, all scored on {report['season']}. The "
                   f"charts below compare the default model ({MODEL_LABELS.get(primary, primary)}) with "
                   "the baseline.")
    else:
        st.caption("Run `xpfpl compare` to add every other model to this table.")
    with st.expander("What these columns mean"):
        st.table(pd.DataFrame(COLUMN_HELP, columns=["COLUMN", "WHAT IT MEASURES", "HOW TO READ IT"]))
        st.markdown("Both metrics are expressed in **FPL points per player per match**, and lower is better. "
                    "The 'players getting minutes' columns are the most relevant when assessing player-selection "
                    "performance.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Does 6 xP really mean six points?**")
        st.altair_chart(_calibration_chart(report["calibration"]), width="stretch")
        st.caption("Players grouped by predicted points. If the blue line follows the dashed line, "
               "predicted points are well calibrated. A lower line at higher predictions indicates "
               "that this model tends to overestimate the highest forecasts. The bars show the margin "
               "of error.")
    with c2:
        st.markdown("**Does it rank players effectively?**")
        st.altair_chart(_decile_chart(_pair(report["deciles"], report), report), width="stretch")
        st.caption("Players are split into ten groups by predicted points, from the lowest-ranked group to "
               "the highest-ranked group. Higher actual scores in the higher-ranked groups indicate that "
               "this model is ordering players effectively. The comparison with the baseline shows whether "
               "this model adds value beyond recent average points.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Is it steady all season, or only in the good weeks?**")
        st.altair_chart(_gameweek_chart(_pair(report["by_gameweek"], report), report), width="stretch")
        st.caption("The typical miss, gameweek by gameweek. A model that only works in quiet weeks "
                   "would spike in the chaotic ones. This stays in a narrow band and beats the baseline "
                   "in most weeks, including blank and double gameweeks.")
    with c2:
        st.markdown("**The captain test**")
        st.altair_chart(_captain_chart(report["captain"], report), width="stretch")
        st.caption("Each gameweek, captain the highest-xP player in the league and see what they scored. "
                   "No model gets near perfect hindsight, and nothing ever will: that is the noise in "
                   "football, not a flaw in the maths. What matters is the gap over a typical starter.")

    st.markdown("**How often is it close?**")
    st.altair_chart(_error_chart(report["errors"]), width="stretch")
    st.caption("Points scored minus points predicted for players getting minutes. The central bars represent "
         "the most common prediction errors, while the right tail represents larger underestimates. "
         "When projected points are close, consider team news and other information not available "
         "to this model.")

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
                   "`xpfpl validate`. Bias is prediction minus actual: positive means optimistic.")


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
            f"Simulating every match {ceiling['sims']} times from the component model's probabilities, a "
            f"*perfect* model (one that knew the true chances) would still score RMSE "
            f"**{ceiling['rmse_median']:.2f}** ({ceiling['rmse_p5']:.2f} to {ceiling['rmse_p95']:.2f}) and R² "
            f"**{ceiling['r2_median']:.3f}** on these players. The gap between that and the table above is "
            "all the room left to improve; the rest is luck.")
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
        st.caption("The same matches, predicted from what was known 1, 2 and 3 gameweeks before. "
                   "Forecasts fade quickly, which is why the optimiser discounts later weeks.")
    groups = pd.DataFrame((comparison or {}).get("return_groups") or report.get("return_groups") or [])
    if len(groups):
        with st.expander("Errors by what actually happened"):
            groups["model"] = groups["model"].map(lambda name: MODEL_LABELS.get(name, name))
            group_table = groups.pivot(index="group", columns="model", values="rmse")
            st.dataframe(group_table.reset_index(), hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.3f")
                                        for c in group_table.columns})
            st.caption("RMSE over every row, split by what each player actually scored. Misses on players who "
                       "didn't play are about minutes; misses on hauls are about spotting the big scores.")


def render_backtest() -> None:
    st.subheader("What would it have scored?")
    runs = backtest.load_results()
    if not runs:
        st.info("No season replay yet. Run `xpfpl backtest --season 2024-25` in the terminal (a few "
                "minutes) to replay a whole season gameweek by gameweek, picking the squad with only "
                "the data available at each deadline.")
        return

    st.markdown(
        "Accuracy scores are one thing; points on the board are another. A backtest replays a past "
        "season from the first deadline to the last, each week rebuilding form from matches already "
        "played, predicting, transferring and picking a captain, then scoring the week for real, "
        "auto-subs and transfer penalties included.")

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
                f"-{s['hit_cost']} pts in penalties" if s["hits"] else "no penalties",
                delta_color="inverse" if s["hits"] else "off")
    m[3].metric("From the armband", f"{s['captain_points']:.0f} pts",
                help="Captain's own score. It counts twice in the total (three times on a Triple Captain).")
    m[4].metric("Left on the bench", f"{s['bench_points']:.0f} pts")

    gws["running"] = gws["points"].cumsum()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Points per gameweek**")
        base = alt.Chart(gws).encode(x=alt.X("gw:O", title="Gameweek",
                                             axis=alt.Axis(values=list(range(1, 39, 4)))))
        bars = base.mark_bar(color=MLP_COLOUR, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            y=alt.Y("points:Q", title="Points (after penalties)"),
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

    st.caption(f"Predicted {s['xp']:.0f} points across the season and scored {s['points'] + s['hit_cost']:.0f} "
               f"before transfer penalties ({s['xp_error_per_gw']:+.2f} per gameweek). Historical replays do not include "
               "the injury and availability information available before a current deadline, so the total "
               "should be interpreted as a conservative estimate. Comparisons between settings are the most "
               "informative use of the result.")

    if len(runs) > 1:
        st.markdown("**All replays**")
        # Replays saved by older versions may not carry every column, so reindex rather than index.
        st.dataframe(pd.DataFrame([r["summary"] for r in runs]).reindex(columns=[
            "season", "model", "horizon", "discount", "ft_value", "max_hits", "plan_transfers",
            "chips", "gws", "points", "points_per_gw", "hits", "transfers"]).rename(columns={
                "season": "Season", "model": "Model", "horizon": "Horizon", "discount": "Discount",
                "ft_value": "FT value", "max_hits": "Max transfer penalties", "plan_transfers": "Plans ahead",
                "chips": "Chips", "gws": "GWs",
                "points": "Points", "points_per_gw": "Per GW", "hits": "Penalties",
                "transfers": "Transfers"}).sort_values("Points", ascending=False),
            hide_index=True, width="stretch",
            column_config={"Per GW": st.column_config.NumberColumn(format=POINTS),
                           "Points": st.column_config.NumberColumn(format="%.0f")})
        st.caption("Compare like with like: the same season and model, one tuning parameter at a time. "
                   "`xpfpl backtest --sweep horizon=3,5,8` runs a batch and ranks them, and "
                   "`xpfpl tune` searches them all and picks the winners.")

    st.dataframe(gws[["gw", "points", "gross", "hits", "transfers", "chip", "xp", "captain_name",
                      "captain_points", "bench_points", "autosubs", "squad_value", "bank"]].rename(columns={
        "gw": "GW", "points": "Net", "gross": "Scored", "hits": "Penalties", "transfers": "Transfers",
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
        f"Each model was trained on the same seasons and asked to predict **{report['season']}**, which "
        f"none of the models had seen ({report['rows']:,} player-matches from players getting minutes). "
        "This model (the default) is set by `config.MODEL`; `xpfpl compare` rebuilds this table.")
    columns = {"model": "MODEL", "description": "WHAT IT IS", "rmse": "RMSE", "mae": "MAE", "r2": "R²",
               "spearman": "Rank corr", "captain_pts_per_gw": "Captain pts/GW", "epochs": "Epochs",
               "seconds": "Train (s)"}
    shown = table[[c for c in columns if c in table]].rename(columns=columns)
    st.dataframe(shown.sort_values("RMSE"), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                for c in ("RMSE", "MAE", "R²", "Rank corr") if c in shown})
    st.caption("Differences of a few hundredths of a point are noise. The captain column is the more "
               "football-shaped test: the points scored by each model's top pick each week.")


def render_tuning() -> None:
    """What `xpfpl tune` chose, how much each setting was worth, and whether it held up on unseen seasons."""
    from xpfpl import robustness

    report = tune.load_report()
    if not report:
        st.info("The tuning parameters in config.py haven't been tuned on this machine. `xpfpl tune` replays "
                "whole seasons with candidate values and prints the config block to paste in.")
        return
    st.subheader("How the tuning parameters were chosen")
    trials = pd.DataFrame(report["trials"])
    st.markdown(
        f"The settings in config.py (how many weeks to look ahead, what a banked free transfer is worth, the "
        f"chip thresholds...) were tried out by replaying **{', '.join(report['seasons'])}** with the "
        f"`{report['model']}` model, a group of related settings at a time ({len(trials)} candidate seasons).")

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
    st.caption("Read the last column with care: one replay of a season moves by about 84 points on luck alone "
               "(see \"Does it hold up?\" below), so a setting worth less than that in a single-replay search "
               "is a guess, not a finding. `xpfpl backtest --paired` compares two settings from the same squad "
               "each week instead, which cuts that noise about five-fold for anything that pays off within a "
               "few weeks (see \"Paired comparison\" in the glossary).")

    retune = robustness.latest_retune()
    if retune:
        table = pd.DataFrame([{"Settings": c["label"], "Points a season": c["mean_points"], "±": c["se"],
                               **{s: p for s, p in (c["points_per_season"] or {}).items()}}
                              for c in retune["confirmation"]])
        st.markdown(
            f"**Checked on seasons the search never saw.** A later, more careful search ({retune['replays']} "
            f"replays per candidate, `{retune['model']}` model, tuned on {', '.join(retune['seasons'])}) was then "
            f"replayed on **{', '.join(retune['confirm_seasons'])}** against today's settings:")
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.0f")
                                    for c in table.columns if c != "Settings"})
        st.caption("\"tuned\" is what that search picked, \"current config\" is what the app uses, \"pre-tuning\" "
                   "the original guesses. They finish within noise of each other, so config.py was left as it is: "
                   "these settings matter far less than the forecasts. The ones that clearly did matter: valuing "
                   "expected price rises, a near-zero bench weight, playing the chips, and not using the Free Hit "
                   "on a small gain.")


def render_robustness() -> None:
    """Six seasons, each predicted by a model trained only on the seasons before it (`xpfpl robustness`)."""
    from xpfpl import robustness

    s = robustness.site_summary(robustness.load_report())
    if not s:
        return
    st.subheader("Does it hold up?")
    seasons = s["seasons"]
    st.markdown(
        f"The accuracy above is one season. `xpfpl robustness` repeats the test on **{len(seasons)} seasons** "
        f"({seasons[0]} to {seasons[-1]}): each is forecast by a model trained only on the seasons before it, "
        "then replayed week by week.")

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
        lines.append(f"**Steady from season to season:** RMSE {ens['rmse_mean']:.3f} ± {ens['rmse_sd']:.3f} "
                     f"({ens['rmse_min']:.3f} to {ens['rmse_max']:.3f}).")
    if s["calibration"]:
        cal = s["calibration"]
        lines.append(f"**xP means what it says:** over all seasons, points = {cal['intercept']:+.2f} + "
                     f"{cal['slope']:.2f} × xP (a perfect forecast would be 0 + 1.00 × xP).")
    if s["p_play"]:
        lines.append(f"**The chance of playing is well judged:** Brier score {s['p_play']['brier']:.3f}, against "
                     f"{s['p_play']['brier_naive']:.3f} for \"share of his last five matches played\".")
    if s["seeds"]:
        same = pd.DataFrame(s["seeds"])["captain_same"].mean()
        lines.append(f"**The captain pick is often a coin toss:** retrained from different random starting points, "
                     f"this model's top captain is the same in {same:.0%} of weeks. The top options are that close.")
    gaps = {g["variant"]: g for g in bt["gaps"]}
    if "baseline" in gaps and bt.get("noise_sd"):
        b = gaps["baseline"]
        lines.append(f"**Worth having:** this model beat the 5-match average by {-b['gap_mean']:.0f} points a season "
                     f"in the replays, in {b['seasons_worse']} of {b['seasons']} seasons. But one replay moves by "
                     f"about {bt['noise_sd']:.0f} points a season on luck alone, so smaller gaps (between models, or "
                     "between settings) can't be told apart.")
    if s["leak_probe"] and all(p["leaking"] == 0 for p in s["leak_probe"]):
        lines.append("**No peeking at the future:** rebuilding every feature from only the matches before a deadline "
                     "gives the same numbers as the full build.")
    st.markdown("\n".join(f"- {line}" for line in lines))
    if len(points):
        with st.expander("Every replay variant"):
            table = points.copy()
            table["Mean"] = table.mean(axis=1)
            st.dataframe(table.sort_values("Mean", ascending=False), width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.0f") for c in table.columns})
            st.caption("Each season's points for the same model under different rules: 'oracle' knows every result "
                       "(the ceiling), 'pre-tuning settings' uses the original guesses, 'chips on' plays chips too.")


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
        "An xP is an average. \"7.1 xP\" could be a steady 6-8 or a coin flip between 2 and 15, and that "
        "is what a captain pick, a Triple Captain or a close transfer turns on. So every forecast also "
        f"plays the next gameweeks **{config.SIM_RUNS:,} times**, and the pages show a player's likely "
        "**range** (the middle 80% of his simulated scores) and his chances of **10+** and of **2 or fewer**.\n\n"
        "Each simulated week draws the goals in every fixture from the expected goals (the betting odds, "
        "else our club ratings), then for each player: whether he plays and for how long, his share of his "
        "side's goals and assists, clean sheets, saves, defensive contributions, and bonus and cards drawn "
        "from history. Teammates rise and fall together, as they do on the day, and each player's "
        "simulated average is matched to his xP. For a team it plays the auto-subs and the vice-captain too, "
        "so the team's average usually sits a little above its XI's xP.\n\n"
        "It doesn't change the picks: the team with the most expected points is the same with or without "
        "simulations, which is also what [Ramezani & Dinh (2026)](https://arxiv.org/abs/2505.02170) found "
        "for simulated forecasts. It shows how sure a pick is: **Plan Ahead** has your team's likely score, "
        "each captain option's odds, how often this week's move beats rolling the transfer or the next-best "
        "move in the same simulated weeks, and how often Triple Captain or Bench Boost would clear its "
        "threshold.")
    report = validate.load_report()
    sim = (report or {}).get("simulation")
    if not sim:
        st.info("Run `xpfpl train` (or `xpfpl validate`) to check the ranges against a held-out season.")
        return
    st.markdown(f"**Were the ranges right?** Checked on {report['season']}, with a model that never saw it "
                f"({sim['rows']:,} player-matches, {sim['sims']} simulations each):")
    m = st.columns(3)
    m[0].metric("Scores inside the range", f"{sim['coverage_80']:.0%}",
                help="Share of real scores inside the simulated 10th-90th percentile band. 80% if the ranges "
                     "are the right width; less would mean too narrow.")
    m[1].metric("Club totals inside the range", f"{sim['club_coverage_80']:.0%}",
                help="The same for each club's total in each match: a test of whether teammates move together as "
                     "much as they do in reality. Above 80% means the simulated club totals are a little too wide.")
    m[2].metric("Spread of points", f"{sim['spread']['simulated']:.1f} vs {sim['spread']['actual']:.1f}",
                help="Variance of points: simulated against real. Close means the simulated world is as wild as "
                     "the real one.")
    c = st.columns(2)
    with c[0]:
        st.markdown("**Chance of 10+**")
        st.altair_chart(_reliability_chart(sim["haul"], "10+"), width="stretch")
    with c[1]:
        st.markdown("**Chance of 2 or fewer**")
        st.altair_chart(_reliability_chart(sim["blank"], "2 or fewer"), width="stretch")
    st.caption("Players grouped by their simulated chance (x) against how often it happened (y); the dashed line is "
               "a perfect match, bars are 95% intervals. The simulation is only as right as the xP it's built "
               "around: where this model over-forecast the top players that season, their chance of 10+ runs high "
               "too. Each club's line-up is drawn as a whole, so a club fields as many players as their chances "
               "of playing add up to (drawn player by player, club totals came out a little wide).")
    _distribution_scores(report, sim)


def _distribution_scores(report: dict, sim: dict) -> None:
    """Log score and RPS of every forecast of the chance of each score (distribution.py)."""
    comparison = _same_season_comparison(report) or {}
    rows = comparison.get("distribution") or sim.get("distribution")
    if not rows:
        return
    st.markdown(
        "**Is the whole spread right?** Two scores for a forecast of the chance of *every* score, lower "
        "better: the **log score** (how surprised the forecast was by what happened; a confident miss costs "
        "a lot) and the **RPS** (how far the forecast's spread sat from the score, so 7 when 8 happened beats "
        "2). The benchmark is what a forecaster with no model would say: the spread of scores that past "
        "players of the same position and similar 5-match form went on to get. **Distribution** is a "
        "PyTorch network that forecasts the chances directly, instead of simulating matches.")
    table = pd.DataFrame(rows)
    table["model"] = table["model"].map(lambda name: MODEL_LABELS.get(name, name))
    st.dataframe(table.rename(columns={"model": "Forecast", "log_score": "Log score", "rps": "RPS",
                                       "rows": "Player-matches"}),
                 hide_index=True, width="stretch",
                 column_config={"Log score": st.column_config.NumberColumn(format="%.3f"),
                                "RPS": st.column_config.NumberColumn(format="%.3f"),
                                "Player-matches": st.column_config.NumberColumn(format="localized")})
    st.caption(f"Players getting minutes on {report['season']}; scores from {distribution.LOW} to "
               f"{distribution.HIGH}, the ends taking the tails. `xpfpl compare` adds the Distribution row.")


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
        f"Everything here is as it stood **before** each match, set against that match's points: the same "
        f"view the models have. (Setting a week's stats against the same week's points would show that goals "
        f"score points, which is no help before the deadline.) Seasons {', '.join(report['seasons'])}, "
        f"players getting minutes ({report['rows']:,} player-matches).")
    pos = st.segmented_control("Position", POSITION_ORDER, default="MID", key="eda_position") or "MID"
    spread = {r["position"]: r for r in report["spread"]}
    if pos in spread:
        r = spread[pos]
        st.markdown(f"**How {pos} points are spread** (per appearance): average {r['mean']:.2f}, "
                    f"half of all scores between {r['p25']:.0f} and {r['p75']:.0f}; "
                    f"{r['share_2_or_fewer']:.0%} were 2 or fewer and {r['share_10_plus']:.1%} were 10+.")
        st.altair_chart(_raincloud(r), width="stretch")
        st.caption("Bars: the share of appearances with each score. Below: the middle 50% (box), 5th-95th "
                   "percentile (line), median (tick), and a sample of single scores. Most appearances are "
                   "a 1 or a 2; the average is pulled up by the rare hauls, which is why xP sits above the typical score.")
    c = st.columns(2)
    with c[0]:
        st.markdown(f"**Linked with points ({pos})**")
        corr = pd.DataFrame([r for r in report["correlations"] if r["position"] == pos])
        if len(corr):
            st.altair_chart(_bar_chart(corr, "rho", "Rank correlation with points", signed=True), width="stretch")
        st.caption("Spearman rank correlation of each feature with the match's points. Many of these move "
                   "together (the 5- and 10-match averages of the same stat), so the list repeats itself.")
    with c[1]:
        st.markdown(f"**What moves this model's forecast ({pos})**")
        shap = pd.DataFrame([r for r in report["shap"] if r["position"] == pos])
        if len(shap):
            st.altair_chart(_bar_chart(shap, "mean_abs", "Average effect on xP (points)", signed=False),
                            width="stretch")
            st.caption("SHAP for the LightGBM model: how far each feature moves a player's xP from the average, "
                       "on average. Unlike the correlations, a feature that only repeats another gets little here.")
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
        "Every gameweek it predicts points for every player, then searches for the best legal squad, "
        "XI and captain. Four steps:")
    c = st.columns(4)
    steps = [
        ("1. Data", "Historical player and fixture information comes from the vaastav archive, while the "
                "current season is updated from the FPL API. **Fetch match data** updates the dataset."),
        ("2. Features", f"For each player and fixture, the system combines recent performance statistics "
                f"averaged over the last {', '.join(map(str, WINDOWS))} matches with team and opponent "
                "strength, home or away status, price and position."),
        ("3. Predict", f"A model turns those numbers into expected points (xP) per fixture - by default "
                       f"`{config.MODEL}`, one of {len(models.NAMES)} you can train and compare. **Retrain** "
                       "refits it on the latest data."),
        ("4. Decide", "An optimiser picks transfers, XI, bench, captain and chips to maximise xP over the "
                      "next few gameweeks, within FPL's rules. By default it holds one squad across those "
                      "weeks: planning transfers week by week is an option, but it scored fewer points "
                      "when past seasons were replayed."),
    ]
    for slot, (title, body) in zip(c, steps):
        with slot.container(border=True):
            st.markdown(f"**{title}**  \n{body}")
    with st.expander("How the parts fit together (the website's About page has the same diagram)"):
        st.graphviz_chart(_flow_diagram(), width="stretch")

    st.subheader("Weekly routine")
    st.markdown(
        "1. Once the sidebar says the gameweek is **complete** (FPL has confirmed its data, usually a few "
        "hours after the last match): **Fetch match data**, **Fetch betting odds**, then **Retrain** "
        "(a few minutes).\n"
        "2. **Gameweek Review**: see how the week went and where this model was wrong.\n"
        "3. Before the deadline: **Refresh live FPL data** for the latest prices and injury flags, then "
        "check **Players & Fixtures** and **Markets** for team news.\n"
        "4. **Plan Ahead**: if you've activated a chip, set it first. Add injury or rotation worries to "
        "**Never pick**, then click **Update plan**. Prefer an alternative from **This plan (...) against the "
        "alternatives**? **Switch to** (with a chip the advice says to PLAY, if you like) fills in "
        "Always/Never pick and the chip for you; a move you made yourself goes in the same two boxes. "
        "Happy with it? **Save as my GW team** (captain and "
        "vice can be changed first); save again whenever you change your mind.\n"
        "5. **My Team**: the saved team's likely score this week and the next few, simulated. Until you "
        "save one it shows last week's team carried over. After the deadline it shows the team you locked "
        "in, until the gameweek is finished; then it moves on by itself. On the website the players stay "
        "hidden before the deadline unless the sidebar's **Website secret word** is typed in.\n"
        "6. Make the moves on the FPL site. The app can't make transfers for you.\n\n"
        "**Fetch match data** and **Refresh live FPL data** both do two things. "
        "Fetch rebuilds the saved training dataset from finished matches, so this model needs retraining "
        "afterwards. Refresh only re-downloads what changes day to day (prices, injury flags, your team) "
        "for the pages you're looking at. It saves nothing and needs no retraining.")

    render_accuracy()
    render_models()
    render_backtest()
    render_robustness()
    render_simulation()
    render_eda()
    render_tuning()

    st.subheader("Glossary")
    search = st.text_input("Filter terms", placeholder="e.g. mlp, horizon, penalty")
    for term, text in GLOSSARY:
        if not search or search.lower() in (term + text).lower():
            with st.expander(term):
                st.write(text)

    st.subheader("Known limitations")
    st.markdown(
        "- Chips you've activated and transfers you've made aren't visible via the FPL API until the "
        "deadline, so set the active chip yourself.\n"
        "- Later weeks of the plan are a route, not a commitment: they assume today's predictions and "
        "get re-planned every week.\n"
        "- Free transfers are estimated by replaying your season. Override them if they look wrong.\n"
        "- Team news comes from FPL's flags and return dates and one site's press-conference summaries, "
        "matched by name; predicted line-ups aren't read, and the press-conference rule isn't tested yet "
        "(no history before 2026-27: `xpfpl scorecard` checks it as the season goes).\n"
        "- Price changes are predicted from form and transfer momentum, not FPL's own progress figures "
        "(the Prices tab shows those, and they're being logged so they can be used once there's enough "
        "history), so treat them as a tie-breaker.\n"
        "- Blank and double gameweeks are handled (a double's two matches add up, a blank is 0) and "
        "tested against past seasons' doubles and blanks, but not yet live this season.")
