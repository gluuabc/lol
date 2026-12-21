"""V6 full Fearless BO5 planner. Run with OMP_NUM_THREADS=1.

python -m draftatlas.series_plan replay --latest 50 --train 80 --samples 8
python -m draftatlas.series_plan recommend request.json --samples 64

Use full_draft request fields plus previous_games in chronological order.
Each previous game needs teams [blue_id,red_id], first ('blue' or 'red'),
actions (20 ordered champion IDs) and winner (team ID). Scores and locks
are derived from these games. Optional candidates is the full legal pool.
Previous games cannot be replaced with an unordered prior_picks list.
Future simulations hold players/patch fixed and alternate side and first
pick by game, independently of results. No future roster data is read.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from . import ban_model, replay
from .dual_pick import DualPick, fit_choice, past
from .events import parse_feed
from .full_draft import Draft, SIDES, assign, schedule


def series_value(probabilities, wins, losses):
    """Backward induction over score states for each sampled draft path."""
    if not (0 <= wins < 3 and 0 <= losses < 3):
        raise ValueError("BO5 is already over or score is invalid")
    if len(probabilities) != 5 - wins - losses:
        raise ValueError("Expected probabilities through the possible fifth game")
    value = {(3, j): 1. for j in range(3)}
    value.update({(j, 3): 0. for j in range(3)})
    for a in range(2, wins-1, -1):
        for b in range(2, losses-1, -1):
            p = probabilities[a+b-wins-losses]
            value[a,b] = p * value[a+1,b] + (1-p) * value[a,b+1]
    return value[wins,losses]


def previous(teams, games):
    scores, locked, bans = Counter(), set(), Counter()
    for g in games:
        if 3 in scores.values() or set(g["teams"]) != set(teams) or g["winner"] not in teams:
            raise ValueError("Invalid series history")
        if locked.intersection(g["actions"]):
            raise ValueError("Previously picked champion reused")
        counts, picks = ban_model.earlier(teams, [g])
        bans.update(counts)
        locked.update(picks)
        scores[g["winner"]] += 1
    return scores, locked, bans


class Planner:
    def __init__(self, model, ban, previous_games=(), **state):
        teams = [state[s+"_team"] for s in SIDES]
        self.score, locked, self.bans = previous(teams, previous_games)
        if 3 in self.score.values():
            raise ValueError("Series complete")
        self.remaining = 5 - len(previous_games)
        self.d = d = Draft(model, prior_picks=locked, **state)
        self.first = state["first"]
        self.ban, self.history = ban
        self.opening = [d.affinity(t, [], []) for t in range(2)]
        self.ban_prior = {}
        self.cache = {}

    def ban_logits(self, t, prefix):
        d = self.d
        features = self.history.features(d.patch, d.teams, d.players, self.first, prefix,
                                         self.bans, d.champs)
        return self.ban.decision_function(features)

    def prior(self, t):
        if t not in self.ban_prior:
            d = self.d
            x = self.history.features(d.patch, d.teams, d.players, SIDES[t], [], Counter(), d.champs)
            self.ban_prior[t] = self.ban.decision_function(x)
        return self.ban_prior[t]

    def evaluate(self, lineups, scores, flip):
        d = self.d
        keys, missing = [], {}
        for left, right in zip(*lineups):
            key = (flip, *[tuple(ids[p] for p in range(5)) for ids in
                  (assign(scores[0], left.tolist()), assign(scores[1], right.tolist()))])
            keys.append(key)
            if key in self.cache or key in missing:
                continue
            game = dict(patch=d.patch)
            for t in (0,1):
                label = SIDES[t ^ flip]
                game[label+"_team"] = d.teams[t]
                game[label] = dict(zip(d.players[t], [d.champs[c] for c in key[1+t]]))
            missing[key] = d.model.win.history.features(game)
        if missing:
            pred = d.model.win.predict(list(missing.values()))
            self.cache.update(zip(missing, 1-pred if flip else pred))
        return np.array([self.cache[k] for k in keys])

    def simulate(self, prefix, options, samples, seed):
        """Shared Gumbel draws across candidate actions; only picks persist."""
        d = self.d
        rng = np.random.default_rng(seed)
        n = samples * len(options)
        ix = np.arange(n)
        locked = np.zeros((n, len(d.champs)), dtype=bool)
        out = []
        for offset in range(self.remaining):
            mask = ~locked
            free = [np.ones((n, 5), dtype=bool) for _ in SIDES]
            lineups = [np.full((n,5), -1, dtype=int) for _ in SIDES]
            known = [] if offset else prefix
            picks = [[], []]
            for c, (t, kind) in zip(known, d.steps):
                mask[:, d.index[c]] = False
                if kind == "pick":
                    picks[t].append(d.index[c])
            scores = self.opening if offset else [
                d.affinity(t, [d.champs[c] for c in picks[t]], [d.champs[c] for c in picks[1-t]])
                for t in (0,1)]
            mass = [softmax(a, axis=1) for a in scores]
            for t in (0,1):
                for p, c in assign(scores[t], picks[t]).items():
                    lineups[t][:,p] = c
                    free[t][:,p] = False
            for j in range(len(known),20):
                t, kind = d.steps[j]
                t ^= offset % 2
                if not offset and j == len(prefix):
                    c = np.repeat(options, samples)
                else:
                    noise = np.tile(rng.gumbel(size=(samples, len(d.champs))), (len(options),1))
                    if kind == "pick":
                        utility = np.log(free[t] @ mass[t] + 1e-30)
                    else:
                        # Approximate future bans with opening priors and remaining player demand.
                        utility = .5*self.prior(t) + .5*np.log(free[1-t] @ mass[1-t] + 1e-30)
                    c = np.where(mask, utility + noise, -np.inf).argmax(axis=1)
                if not mask[ix,c].all():
                    raise ValueError("No legal completion")
                mask[ix,c] = False
                if kind == "pick":
                    p = np.where(free[t], scores[t][:,c].T, -np.inf).argmax(axis=1)
                    free[t][ix,p] = False
                    lineups[t][ix,p] = c
            for lineup in lineups:
                if (lineup < 0).any():
                    raise ValueError("Incomplete lineup")
                locked[ix[:,None], lineup] = True
            out.append(self.evaluate(lineups, scores, offset % 2).reshape(len(options), samples))
        return np.array(out)

    def recommend(self, actions, samples=8, seed=42):
        d = self.d
        if (samples < 1 or len(actions) >= 20 or len(set(actions)) != len(actions)
                or d.locked.intersection(actions)):
            raise ValueError("Invalid samples or prefix")
        for c in actions:
            if c not in d.index:
                if d.explicit:
                    raise ValueError("Unexpected champion")
                d.index[c] = len(d.champs)
                d.champs.append(c)
                d.cache.clear()
                self.ban_prior.clear()
                self.opening = [d.affinity(t, [], []) for t in range(2)]
        if len(d.champs) < 20 + 10*(self.remaining-1):
            raise ValueError("Supply the full tournament champion pool")
        t, kind = d.steps[len(actions)]
        if kind == "pick":
            top = d.recommend(actions, samples=samples, seed=seed, top_k=10)["recommendations"]
            options = [d.index[r["champion_id"]] for r in top]
        else:
            logits = self.ban_logits(t, actions)
            options = [j for j in np.argsort(-logits, kind="stable") if d.champs[j] not in actions][:10]
        prob = self.simulate(actions, options, samples, seed)
        if t:
            prob = 1-prob
        a, b = self.score[d.teams[t]], self.score[d.teams[1-t]]
        value = series_value(prob, a, b)
        local = int(prob[0].mean(axis=1).argmax())
        rows = []
        for i, c in enumerate(options):
            delta = value[i] - value[local]
            rows.append(dict(champion_id=d.champs[c], name=d.model.win.history.names.get(d.champs[c], d.champs[c]),
                             single_rank=i+1, game_win=float(prob[0,i].mean()), series_win=float(value[i].mean()),
                             paired_se=float(delta.std(ddof=1)/np.sqrt(samples)) if samples > 1 else None))
        best_game = rows[local]
        # Compare paired trajectories with the V4/V5 incumbent. Keep its
        # ranking unless the gain clears a practical and Monte Carlo margin.
        # This gate is a heuristic, not a confidence interval for real wins.
        for i, row in enumerate(rows):
            gap = value[i] - value[0]
            se = float(gap.std(ddof=1)/np.sqrt(samples)) if samples > 1 else None
            row["vs_incumbent"] = float(gap.mean())
            row["vs_incumbent_se"] = se
            row["promote"] = bool(i and se is not None and gap.mean() > .005 + 2*se)
        rows.sort(key=lambda r: (not r["promote"], -r["series_win"] if r["promote"] else r["single_rank"]))
        return dict(side=SIDES[t], action=kind, score=[a,b], best_game=best_game, recommendations=rows)


def replay_one(model, ban, roster, actions, samples):
    games, results = [], []
    for number, frame in actions.groupby("game_number", sort=True):
        if number != len(games) + 1:
            raise ValueError("Incomplete or nonconsecutive BO5 history")
        frame = frame.sort_values("action_order")
        g = roster.loc[roster.game_key == frame.game_key.iloc[0]]
        teams = [g.loc[g.side==s,"team_id"].iloc[0] for s in SIDES]
        first = SIDES[teams.index(frame.team_id.iloc[0])]
        planner = Planner(model, ban, games, patch=g.patch.iloc[0], first=first,
                          **{s+"_team": teams[i] for i,s in enumerate(SIDES)},
                          **{s+"_players": g.loc[g.side==s,"player_id"].tolist() for s in SIDES})
        prefix = []
        for i, row in enumerate(frame.itertuples()):
            r = planner.recommend(prefix, samples, 42+i)
            assert r["action"] == row.action_type and teams[SIDES.index(r["side"])] == row.team_id
            options = r["recommendations"]
            hit = next((j for j,x in enumerate(options,1) if x["champion_id"] == row.champion_id),11)
            old = next((x["single_rank"] for x in options if x["champion_id"] == row.champion_id),11)
            best = options[0]
            local = next(x for x in options if x["single_rank"] == 1)
            validation = 0.
            if best["champion_id"] != local["champion_id"]:
                # Independent common random numbers to reduce selection bias.
                pair = [planner.d.index[x["champion_id"]] for x in (best, local)]
                check = planner.simulate(prefix, pair, 3*samples, 10042+i)
                if r["side"] == "red":
                    check = 1-check
                scores = series_value(check, *r["score"])
                validation = float((scores[0]-scores[1]).mean())
            results.append(dict(check=validation, candidate=best["name"], incumbent=local["name"],
                                actual=row.champion_name, score=r["score"], game=int(number), step=i+1, kind=r["action"], rank=hit, old=old,
                                changed=best["champion_id"] != local["champion_id"],
                                cost=local["game_win"]-best["game_win"],
                                gain=best["series_win"]-local["series_win"]))
            prefix.append(row.champion_id)
        games.append(dict(teams=teams, first=first, actions=prefix, winner=g.loc[g.won,"team_id"].iloc[0]))
    final = Counter(g["winner"] for g in games)
    if max(final.values()) != 3:
        raise ValueError("Incomplete BO5")
    return results


def summary(batches):
    rows = [r for batch in batches for r in batch]
    def stats(group):
        changed = [r for r in group if r["changed"]]
        return dict(n=len(group), changes=len(changed),
                    positive_checks=sum(r["check"] > 0 for r in changed),
                    mean_check=float(np.mean([r["check"] for r in changed])) if changed else None,
                    **{f"{name}_top{k}": sum(r[metric] <= k for r in group)
                       for name, metric in (("single", "old"), ("series", "rank")) for k in (1,3,5)})
    return dict(series=len(batches), games=len(rows)//20, all_actions=stats(rows),
                lengths=Counter(len(b)//20 for b in batches),
                **{kind:stats([r for r in rows if r["kind"] == kind]) for kind in ("pick","ban")},
                by_game=[stats([r for r in rows if r["game"]==i]) for i in range(1,6)])


def run(job):
    sid, choice, ban, samples = job
    sessions = parse_feed(replay.paths.source / "lol" / f"events_{sid}_grid.jsonl.zst", sid)[0]
    valid = [s for s in sessions.values() if s and s.get("valid")]
    if len(valid) != 1 or valid[0].get("format") != "best-of-5":
        return None
    actions = ban_model.load_feed(sid)
    if actions is None or not valid[0].get("finished"):
        raise ValueError(f"Unverified BO5 {sid}")
    group = replay.players.loc[replay.players.series_id == sid]
    model = DualPick(replay.teams, replay.players, as_of=group.started_at.min(), series_id=sid, choice=choice)
    return replay_one(model, ban, group, actions, samples)


@threadpool_limits.wrap(limits=1)
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["replay","recommend"])
    parser.add_argument("request", type=Path, nargs="?")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--latest", type=int, default=50)
    parser.add_argument("--train", type=int, default=80)
    parser.add_argument("--samples", type=int, default=8)
    args = parser.parse_args()
    if min(args.train, args.latest, args.workers, args.samples) < 1:
        parser.error("Expected positive counts")
    replay.init()
    players = replay.players
    index = players.groupby("series_id").started_at.min().sort_values(kind="stable")
    if args.mode == "recommend":
        if not args.request:
            parser.error("Supply request.json")
        state = json.loads(args.request.read_text())
        cutoff = pd.Timestamp(state.pop("as_of"))
        sid = state.pop("series_id", None)
        players = players.loc[players.series_id.ne(sid)]
    else:
        held = index.tail(args.latest)
        cutoff = held.min()
    training = past(players, cutoff-pd.Timedelta(hours=6))
    train_ids = index[index.index.isin(training.series_id)].tail(args.train).index
    with ProcessPoolExecutor(args.workers, initializer=replay.init) as executor:
        feeds = dict(zip(train_ids, executor.map(ban_model.load_feed, train_ids)))
    good = [sid0 for sid0 in train_ids if feeds[sid0] is not None]
    if not good:
        raise ValueError("No validated training feeds")
    classifier, history, advance = ban_model.walk(players, pd.concat([feeds[k] for k in good]), good, set())
    advance(cutoff)
    ban = classifier, history
    if args.mode == "recommend":
        model = DualPick(replay.teams, replay.players, as_of=cutoff, series_id=sid)
        actions = state.pop("actions")
        result = Planner(model, ban, **state).recommend(actions, args.samples)
    else:
        choice = fit_choice(training)
        with ProcessPoolExecutor(args.workers, initializer=replay.init) as executor:
            jobs = [(s, choice, ban, args.samples) for s in held.index]
            batches = [b for b in executor.map(run, jobs) if b is not None]
        if not batches:
            raise ValueError("No BO5 feeds in evaluation window")
        result = summary(batches)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
