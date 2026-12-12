import { Flow } from "../components/Flow";
import { PAPER } from "../components/Simulation";
import { Segmented } from "../components/ui";
import type { Accuracy } from "../data";
import { dec, int, pct } from "../format";
import { ROTATION } from "../midweek";
import { useData, useHash, useSite } from "../site";
import Report from "./Report";

// The landing page: what the project is and how it works, in plain language. Every number comes
// from the exported reports, so it stays current each time the site is published.

const STEPS = [
  { title: "Collect", text: "Every player's stats in every Premier League match since 2016, plus betting odds." },
  { title: "Forecast", text: "This model predicts how many points each player will score in the next few gameweeks." },
  { title: "Pick", text: "An optimiser finds the best legal team, transfers, captain and chips for those forecasts." },
  { title: "Check", text: "After every gameweek, the forecasts are scored against what really happened." },
];

/** About: the plain-language overview (#about) or the technical report (#about/report). */
export default function About() {
  const view = useHash().split("/")[1] === "report" ? "report" : "overview";
  return (
    <>
      <h2>About</h2>
      <div className="about-switch">
        <Segmented label="About" value={view} onChange={(v) => { window.location.hash = v === "report" ? "about/report" : "about"; }}
                   options={[{ value: "overview", label: "Overview" }, { value: "report", label: "Technical report" }]} />
      </div>
      {view === "report" ? <Report /> : <Overview />}
    </>
  );
}

function Overview() {
  const site = useSite();
  const report = useData<Accuracy>("accuracy.json");
  const comparison = report?.comparison;
  const models: { model: string; mae: number }[] = comparison?.models ?? [];
  const mae = (name: string) => models.find((m) => m.model === name)?.mae;
  const ours = mae(site.meta.model);
  const baseline = mae("baseline");
  const fpl = mae("FPL xP");
  const ceiling = comparison?.ceiling?.mae_median as number | undefined;
  // Season replays (`xpfpl robustness`): each season played by a model trained only on the seasons before it.
  const replays = report?.robustness?.backtest;
  const seasonMean = (variant: string): number | undefined => {
    const bySeason = replays?.points?.[variant] as Record<string, number> | undefined;
    const values = bySeason ? Object.values(bySeason) : [];
    return values.length ? values.reduce((a, b) => a + b, 0) / values.length : undefined;
  };
  const replayModel = seasonMean("ensemble");
  const replayBaseline = seasonMean("baseline");
  const replaySeasons = report?.robustness?.seasons as string[] | undefined;
  const noise = replays?.noise_sd as number | undefined;
  const trainedOn = report?.validation?.trained_on as string | undefined;
  const rotation = report?.rotation;
  const groups = rotation ? Object.entries(rotation.groups).filter(([, g]) => g.rows > 0) : [];
  const simulation = report?.validation?.simulation;

  return (
    <article className="about">
      <p className="lede">
        xP-FPL (Expected Points for FPL) is a personal project that predicts how many points every Fantasy Premier
        League player is likely to score in the coming gameweeks. A machine-learning model, trained on every Premier
        League season since 2016-17, makes the forecasts. An optimiser then turns them into a team each week, picking the
        starting eleven, captain and transfers, and deciding when to play a chip.
      </p>
      <p>
        This site is the project's public record for the {site.meta.season} season: what this {site.meta.model} model expected before each
        deadline, what actually happened, how accurate it has been, and how its own team is doing.
      </p>
      <p>
        "xP" means <strong>expected points</strong>: the average score a player would get if the same match could be
        played many times over. A striker on 6 xP won't score exactly 6. He might blank or get 15, but over a season
        those forecasts should add up.
      </p>

      <div className="steps">
        {STEPS.map((s, i) => (
          <div className="step" key={s.title}>
            <div className="step-number">{i + 1}</div>
            <div className="step-title">{s.title}</div>
            <div className="step-text">{s.text}</div>
          </div>
        ))}
      </div>

      <h3>How it fits together</h3>
      <p>
        Data comes in at the top and a team comes out at the bottom. Tap a box for the details, or read the{" "}
        <a href="#about/report">technical report</a> for how each part is built and tested, with charts.
      </p>
      <Flow horizon={report?.tuning?.chosen?.horizon ?? 3} />

      <h3>1. The data</h3>
      <p>
        This model learns from every player in every Premier League match since the 2016-17 season: about a quarter of a
        million player-matches, with minutes, goals, assists, clean sheets, bonus points and, for recent seasons,
        expected goals (xG). It also uses odds from Polymarket, a betting market, which often reacts to team news
        before anyone else. All of it is kept in a free, downloadable <a href="#data">archive</a>.
      </p>

      <h3>2. The forecast</h3>
      <p>
        For each player and each upcoming match, this model looks at the kind of things an experienced FPL manager
        weighs up:
      </p>
      <ul>
        <li><strong>Form</strong>: points, minutes, goals, assists and xG over the last few matches and the last season or so.</li>
        <li><strong>Role</strong>: does he start, play the full 90, take the big chances? Is he his club's first choice?</li>
        <li><strong>The fixture</strong>: how strong both clubs are, home or away, and how many goals the betting odds expect.</li>
        <li><strong>The crowd</strong>: how many managers are buying or selling him before the deadline, which often
          reflects injury news the stats can't see yet.</li>
        <li><strong>Midweek matches</strong>: whether his club played a cup or European match that week, and how
          many minutes he got in it.</li>
      </ul>
      <p>
        It learned how those things relate to points by studying past seasons.{" "}
        {site.meta.model === "mlp"
          ? <>This model is a small neural network built with a machine-learning library.</>
          : <>This model is "{site.meta.model}": {site.meta.model_description}.</>}{" "}
        Its forecast is then adjusted for the <a href="#news">team news</a> (FPL's injury flags and return dates, and the
        managers' press conferences), and double gameweeks count both matches.
      </p>
      <p>
        <strong>Midweek matches.</strong> A club with a Champions League match on Tuesday might rest its stars on
        Saturday. In the data since 2025-26, that doesn't show up: regular starters at clubs in Europe score no less
        after a midweek match than in other weeks. A squad player's midweek role does tell you something. One who
        wasn't used midweek tends to score less than this model expects that weekend, and one who played tends to score
        more. So once the midweek match has been played, the next gameweek's forecast for each player at that club is
        multiplied by:
      </p>
      {groups.length > 0 && (
        <table className="compact">
          <thead><tr><th>Before the weekend</th><th className="num">Forecast ×</th><th className="num">Player-matches</th></tr></thead>
          <tbody>
            {groups.map(([name, g]) => (
              <tr key={name}>
                <td>{ROTATION[name] ?? name}</td>
                <td className="num">{dec(g.factor)}</td>
                <td className="num">{int(g.rows)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <p>
        A regular starter is one who has averaged 60 minutes or more over his last five matches.{" "}
        {rotation && <>The numbers come from {rotation.seasons.join(" and ")}, and are pulled towards 1 where there are
          few matches to go on.</>}{" "}
        Later gameweeks aren't adjusted, but the <a href="#next">Next Gameweek</a> page marks each club's midweek matches.
      </p>

      <h3>3. Picking the team</h3>
      <p>
        A good forecast isn't enough on its own: the team still has to fit FPL's rules. An <strong>optimiser</strong> takes
        every player's forecast for the next three gameweeks and searches every legal squad for the one worth the most
        points: £100m budget, two keepers, five defenders, five midfielders and three forwards, no more than three
        from one club, and a valid formation. Along the way it decides:
      </p>
      <ul>
        <li><strong>Transfers</strong>: whether a move beats keeping the squad, or whether to save the free transfer for later.</li>
        <li><strong>Captain</strong>, the starting eleven and the bench order.</li>
        <li><strong>Chips</strong>: whether this week's gain from a Wildcard, Free Hit, Triple Captain or Bench Boost is big enough.</li>
      </ul>
      <p>
        Weeks further ahead count for a little less, because forecasts get less reliable the further out they go.
      </p>

      <h3>What could happen: simulating each gameweek</h3>
      <p>
        An xP is an average, and averages hide risk. Two players on 6 xP can be very different picks: one reliably
        gets 5 to 7, the other blanks half the time and hauls now and then. So after each forecast the computer plays the
        coming gameweeks <strong>thousands of times</strong> (a <em>Monte Carlo</em> simulation). In every simulated week it
        draws how many goals each side scores, from the betting odds or this model's club ratings. Then, for each player, it
        draws whether he plays and for how long, his share of his side's goals and assists, clean sheets, saves, defensive
        actions, and bonus points and cards based on what's happened in the past. Teammates have good and bad days together,
        as they do in real life. Over all the simulations each player still averages his xP, so this shows how spread out the
        points could be without changing how many are expected.
      </p>
      <p>
        That gives every player a likely <strong>range</strong> (where he scores 8 weeks out of 10) and his chances of
        <strong> 10 or more</strong> and of <strong>2 or fewer</strong>, shown on <a href="#next">Next Gameweek</a>. For{" "}
        <a href="#model-team">This Model's Team</a> it also handles auto-subs and the vice-captain, giving the team a likely
        score, the odds of each captain option, and the chance a Triple Captain or Bench Boost would pay off.
        {simulation && <> Tested on {report?.validation?.season}, {pct(simulation.coverage_80)} of real scores landed inside
          their simulated range, where 80% means the ranges are the right width.</>} Scored on the chance it gave every possible
        score, the simulation also beat a neural network trained to forecast those chances directly.
      </p>
      <p>
        The simulations don't change the picks. With FPL's scoring, the team with the most expected points is the same whether
        you average thousands of simulated weeks or not. A study of FPL team selection found the same thing: simulating a
        player's points and averaging them did no better than the plain average (<a href={PAPER}>Ramezani &amp; Dinh,
        2026</a>). What the simulations add is how sure a pick is: whether a captain call or a transfer is clear-cut or a
        coin flip.
      </p>

      <h3>4. Checking it</h3>
      <p>
        <strong>Scoring the forecasts.</strong> This {site.meta.model} model was trained on {trainedOn ?? "past seasons"} and then tested on
        {" "}{comparison?.season ?? "the next season"}, a season it had never seen.
        {ours !== undefined && (
          <> For players who got on the pitch, its forecasts were off by <strong>{dec(ours)} points</strong> per match on
          average.{baseline !== undefined && <> A simple "average of his last five matches" was off by {dec(baseline)}</>}
          {fpl !== undefined && <>, and FPL's own expected points by {dec(fpl)}</>}.</>
        )}
        {ceiling !== undefined && (
          <> That sounds like a lot, but football is noisy: even a "perfect" model that knew each player's true chances
          would be off by about {dec(ceiling)}, because a deflected goal or a missed penalty can't be predicted.</>
        )}{" "}
        This season, every forecast is saved before each deadline and scored once the results are in.
      </p>
      <p>
        <strong>Backtesting.</strong> To test the team picking, the whole system replays past seasons one deadline at a
        time, seeing only what was known before each deadline. It picks a team, makes transfers, scores the real points
        and moves on to the next week.
        {replayModel !== undefined && replaySeasons && <> Replaying {replaySeasons.length} seasons ({replaySeasons[0]} to{" "}
          {replaySeasons[replaySeasons.length - 1]}), each with this model trained only on the seasons before it, it averaged
          about <strong>{int(replayModel)} points a season</strong>
          {replayBaseline !== undefined && <>, against {int(replayBaseline)} picking by the average of each player's last five matches</>}.</>}
        {" "}The settings, such as how many weeks to look ahead and how much a free transfer is worth, were tested the same
        way. They matter much less than the forecasts
        {noise !== undefined && <>: a replayed season moves by about {int(noise)} points on luck alone, more than most of
          them are worth</>}. So settings are also compared from the same squad: at every deadline both start from the same team
        and are scored over the same few weeks, which takes most of the luck out.
      </p>

      <h3>What's on this site</h3>
      <ul>
        <li><a href="#accuracy">This Model's Accuracy</a>: the full test results.</li>
        <li><a href="#gameweeks">Past Gameweeks</a>: every result, the cup and European matches before it, and each
          player's points against their forecast.</li>
        <li><a href="#next">Next Gameweek</a>: the forecast for the coming gameweek, captain picks, and each club's
          fixtures and midweek matches.</li>
        <li><a href="#model-team">This Model's Team</a>: a paper FPL team that does whatever this model says, decided before
          every deadline and scored like any other team.</li>
        <li><a href="#players">Players</a>: every player's season, week by week.</li>
        <li><a href="#markets">Markets</a>: what the betting odds said before each deadline, next to what happened. Upcoming
          matches' odds are refreshed regularly.</li>
        <li><a href="#data">Data</a>: the archive behind all of it, free to download.</li>
      </ul>

      <p className="note">
        This is a learning project, not advice: check the team news yourself before any deadline. It isn't affiliated
        with the Premier League, Fantasy Premier League or Polymarket.
        {site.meta.repo && <> The code is <a href={site.meta.repo}>on GitHub</a>.</>}
      </p>
    </article>
  );
}
