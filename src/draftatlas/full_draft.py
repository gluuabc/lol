"""Single-game 20-action draft. Run python -m draftatlas.full_draft --help.

recommend request.json uses as_of (UTC), series_id, patch, blue_team,
red_team, blue_players and red_players (five string IDs each), first
('blue' or 'red'), and actions (ordered champion IDs, 0 to 19 entries).
Optional prior_picks and candidates supply Fearless locks and the full
tournament roster. Without candidates use champions observed before cutoff.
replay --latest 50 runs locally against authorized feeds. No outcomes,
future actions or final champion assignments enter a live decision.
"""
import argparse
from copy import copy
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax

from . import replay
from .config import Paths
from .dual_pick import DualPick, fit_choice, past
from .events import ACTION_COLUMNS, check_states, parse_feed
from .io import parquet
from .last_pick import _id

SIDES = ("blue", "red")
ORDER = tuple(zip(map(int, "010101" "011001" "1010" "1001"),
                  ["ban"] * 6 + ["pick"] * 6 + ["ban"] * 4 + ["pick"] * 4))


def schedule(first):
    return [(relative ^ SIDES.index(first), action) for relative, action in ORDER]


def assign(scores, picks):
    """Maximize joint player affinity, allowing earlier flex picks to move."""
    if not picks:
        return {}
    rows, cols = linear_sum_assignment(scores[:, picks], maximize=True)
    return {int(i): picks[j] for i, j in zip(rows, cols)}


class Draft:
    def __init__(self, model, *, patch, blue_team, red_team, blue_players, red_players,
                 first, prior_picks=(), candidates=None):
        self.model, self.patch = model, _id(patch)
        self.teams = [_id(blue_team), _id(red_team)]
        self.players = [sorted(blue_players), sorted(red_players)]
        if (len(set(self.teams)) != 2 or any(len(p) != 5 for p in self.players)
                or len({_id(p) for group in self.players for p in group}) != 10):
            raise ValueError("Expected distinct teams and ten distinct players")
        self.steps = schedule(first)
        self.locked = {_id(c) for c in prior_picks}
        self.explicit = candidates is not None
        source = model.h.total if candidates is None else candidates
        self.champs = sorted({_id(c) for c in source} - self.locked)
        self.index = {c: i for i, c in enumerate(self.champs)}
        self.cache = {}

    def affinity(self, side, own, enemy):
        key = side, tuple(own), tuple(enemy)
        if key not in self.cache:
            h = self.model.h
            features = [h.features(p, self.teams[side], self.patch, own, enemy, c)
                        for p in self.players[side] for c in self.champs]
            logits = self.model.choice.decision_function(features).reshape(5, -1)
            self.cache[key] = logits
        return self.cache[key]

    def rollout(self, picks, scores, available, step, shortlist, samples, seed):
        side, action = self.steps[step]
        rng = np.random.default_rng(seed)
        count = len(shortlist) * samples
        mask = np.broadcast_to(available, (count, len(available))).copy()
        lineups = [np.full((count, 5), -1, dtype=int) for _ in SIDES]
        free = [np.ones((count, 5), dtype=bool) for _ in SIDES]
        for t in range(2):
            for player, champ in assign(scores[t], picks[t]).items():
                lineups[t][:, player] = champ
                free[t][:, player] = False
        idx = np.arange(count)
        # Hold prefix affinities fixed during short simulations. Reuse random
        # draws across alternatives so noise does not favor one candidate.
        for j in range(step, 20):
            actor, kind = self.steps[j]
            t = actor if kind == "pick" else 1 - actor
            if j == step:
                chosen = np.repeat(shortlist, samples)
            else:
                mass = free[t].astype(float) @ softmax(scores[t], axis=1)
                noise = np.tile(rng.gumbel(size=(samples, len(available))), (len(shortlist), 1))
                chosen = np.where(mask, np.log(mass + 1e-30) + noise, -np.inf).argmax(axis=1)
            mask[idx, chosen] = False
            if kind == "pick":
                fit = np.where(free[t], scores[t][:, chosen].T, -np.inf)
                player = fit.argmax(axis=1)
                lineups[t][idx, player] = chosen
                free[t][idx, player] = False
        games = []
        for i in idx:
            game = dict(blue_team=self.teams[0], red_team=self.teams[1], patch=self.patch)
            for t, label in enumerate(SIDES):
                ids = lineups[t][i].tolist()
                if -1 in ids or len(set(ids)) != 5:
                    raise RuntimeError("Incomplete simulation")
                game[label] = {self.players[t][p]: self.champs[c] for p, c in assign(scores[t], ids).items()}
            games.append(self.model.win.history.features(game))
        probs = self.model.win.predict(games).reshape(len(shortlist), samples)
        return (probs if side == 0 else 1 - probs).mean(axis=1)

    def recommend(self, actions, *, samples=8, seed=42, top_k=5):
        step = len(actions)
        if step >= 20 or samples < 1 or top_k < 1 or len(set(actions)) != step:
            raise ValueError("Expected a unique prefix of 0-19 actions and positive sizes")
        chosen = [[], []]
        mask = np.ones(len(self.champs), dtype=bool)
        for c, (actor, kind) in zip(actions, self.steps):
            if _id(c) in self.locked or (self.explicit and c not in self.index):
                raise ValueError("Champion unavailable")
            if c in self.index:
                mask[self.index[c]] = False
            if kind == "pick":
                chosen[actor].append(c)
        if mask.sum() < 20 - step:
            raise ValueError("Too few eligible champions to finish draft")
        # A previously unseen public pick can enter the state, never the
        # pre-game candidate pool. Give it a neutral assignment fallback.
        scores = [self.affinity(t, chosen[t], chosen[1-t]) for t in range(2)]
        unseen = [c for group in chosen for c in group if c not in self.index]
        if unseen:
            extended = copy(self)
            extended.champs = self.champs + unseen
            extended.index = {c: i for i, c in enumerate(extended.champs)}
            extended.cache = {}
            return extended.recommend(actions, samples=samples, seed=seed, top_k=top_k)
        picks = [[self.index[c] for c in group] for group in chosen]
        priority = []
        for t in range(2):
            fixed = assign(scores[t], picks[t])
            remaining = [p for p in range(5) if p not in fixed]
            if not remaining:
                priority.append(np.zeros(len(mask)))
                continue
            mass = softmax(np.where(mask, scores[t][remaining], -np.inf), axis=1).mean(axis=0)
            priority.append(mass)
        actor, kind = self.steps[step]
        # Bans target opposing demand while protecting one's own comfort picks.
        utility = np.log(priority[actor if kind == "pick" else 1-actor] + 1e-30)
        if kind == "ban":
            utility -= .25 * np.log1p(priority[actor] * mask.sum())
        order = np.argsort(-np.where(mask, utility, -np.inf), kind="stable")[:min(max(10, top_k), mask.sum())]
        projected = self.rollout(picks, scores, mask, step, order, samples if step < 19 else 1, seed)
        rows = [dict(champion_id=self.champs[c], name=self.model.win.history.names.get(self.champs[c], self.champs[c]),
                     projected_win=float(w), priority_rank=i+1, score=float(utility[c] + 2*(w-.5)))
                for i, (c, w) in enumerate(zip(order, projected))]
        rows.sort(key=lambda r: (-r["score"], r["champion_id"]))
        return dict(step=step+1, side=SIDES[actor], action=kind, recommendations=rows[:top_k])


def run_series(job):
    sid, choice, samples = job
    raw = replay.raw
    sessions = parse_feed(replay.paths.source / "lol" / f"events_{sid}_grid.jsonl.zst", sid)[0]
    actions, checks = check_states(sid, sessions, *[
        raw[k].loc[raw[k].series_id.eq(sid) & raw[k].title.eq("lol")] for k in ("games", "rosters")])
    if not checks or any(c["status"] != "PASS" for c in checks):
        raise ValueError(f"Invalid feed {sid}")
    actual = pd.DataFrame(actions, columns=ACTION_COLUMNS)
    group = replay.players.loc[replay.players.series_id == sid]
    if set(actual.game_key) != set(group.game_key):
        raise ValueError("Incomplete series")
    model = DualPick(replay.teams, replay.players, as_of=group.started_at.min(), series_id=sid, choice=choice)
    return replay_actions(model, group, actual, samples)


def replay_actions(model, group, actual, samples):
    results, prior = [], set()
    for number, frame in actual.groupby("game_number", sort=True):
        frame = frame.sort_values("action_order")
        if len(frame) != 20 or frame.action_order.nunique() != 20 or frame.champion_id.nunique() != 20:
            raise ValueError("Invalid order")
        roster = group.loc[group.game_key == frame.game_key.iloc[0]]
        teams = {side: roster.loc[roster.side == side, "team_id"].iloc[0] for side in SIDES}
        first = next(side for side in SIDES if teams[side] == frame.team_id.iloc[0])
        draft = Draft(model, patch=roster.patch.iloc[0], first=first, prior_picks=prior,
                      **{s+"_team": teams[s] for s in SIDES},
                      **{s+"_players": roster.loc[roster.side == s, "player_id"].tolist() for s in SIDES})
        prefix = []
        for i, row in enumerate(frame.itertuples()):
            result = draft.recommend(prefix, samples=samples, seed=42+i, top_k=10)
            if result["action"] != row.action_type or teams[result["side"]] != row.team_id:
                raise ValueError("Action sequence mismatch")
            rank = next((j for j, r in enumerate(result["recommendations"], 1)
                         if r["champion_id"] == row.champion_id), 11)
            results.append((i+1, rank, row.champion_id in draft.index, number))
            prefix.append(row.champion_id)
        prior.update(frame.loc[frame.action_type == "pick", "champion_id"])
    return results


def report(rows):
    def counts(items):
        return dict(n=len(items), available=sum(int(r[2]) for r in items),
                    **{f"top{k}": sum(r[1] <= k for r in items) for k in (1, 3, 5)})
    return {"overall": counts(rows),
            **{kind: counts([r for r in rows if ORDER[r[0]-1][1] == kind]) for kind in ("pick", "ban")},
            "phases": [counts([r for r in rows if a <= r[0] <= b]) for a, b in [(1,6),(7,12),(13,16),(17,20)]],
            "steps": [counts([r for r in rows if r[0] == i]) for i in range(1,21)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["recommend", "replay"])
    parser.add_argument("request", nargs="?", type=Path)
    parser.add_argument("--latest", type=int, default=50)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--samples", type=int, default=8)
    args = parser.parse_args()
    teams, players = (parquet(Paths.load().output, name) for name in ("team_game", "player_game"))
    if min(args.latest, args.workers, args.samples) < 1:
        parser.error("Expected positive counts")
    if args.mode == "recommend":
        if not args.request:
            parser.error("Supply request.json")
        state = json.loads(args.request.read_text())
        model = DualPick(teams, players, as_of=state.pop("as_of"), series_id=state.pop("series_id", None))
        actions = state.pop("actions")
        result = Draft(model, **state).recommend(actions, samples=args.samples)
    else:
        index = teams.groupby("series_id").started_at.min().sort_values(kind="stable").tail(args.latest)
        choice = fit_choice(past(players, index.min()-pd.Timedelta(hours=6)))
        with ProcessPoolExecutor(args.workers, initializer=replay.init) as pool:
            batches = pool.map(run_series, [(sid, choice, args.samples) for sid in index.index])
            result = report([row for batch in batches for row in batch])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
