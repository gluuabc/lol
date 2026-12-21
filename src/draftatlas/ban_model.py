"""V5 independent ban ranker. Keep training data and results local.

PYTHONPATH=src OMP_NUM_THREADS=1 python -m draftatlas.ban_model replay
PYTHONPATH=src OMP_NUM_THREADS=1 python -m draftatlas.ban_model recommend request.json

Same request as full_draft. Picks delegate to V4. For a later game pass
earlier games' ordered actions in previous_games (each with first, actions)
and/or prior_picks. No champion assignments from the current game are used.
Ban scores measure behavior, not causal benefit or win probability.
"""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import json
from math import log1p
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from . import replay
from .dual_pick import DualPick
from .events import ACTION_COLUMNS, check_states, parse_feed
from .full_draft import SIDES, Draft, schedule, report


class History:
    def __init__(self):
        self.count = Counter()
        self.players = Counter()
        self.users = {}
        self.recent = deque()
        self.recent_bans = Counter()
        self.champs = set()

    def add_roster(self, roster):
        for p, c in zip(roster.player_id, roster.champion_id):
            self.players[p, c] += 1
            self.users.setdefault(c, set()).add(p)
            self.champs.add(c)

    def observe(self, patch, teams, first, actions):
        bans = []
        for i, ((side, kind), c) in enumerate(zip(schedule(first), actions)):
            if kind == "pick":
                self.count["pick", c] += 1
                self.count["picked", patch, c] += 1
                continue
            bans.append(c)
            phase = int(i >= 12)
            for key in [("ban",), ("phase", phase), ("slot", i), ("patch", patch),
                        ("patch_phase", patch, phase), ("team", teams[side]),
                        ("target", teams[1-side]), ("team_phase", teams[side], phase),
                        ("target_phase", teams[1-side], phase), ("side", side)]:
                self.count[(*key, c)] += 1
        self.recent.append(bans)
        self.recent_bans.update(bans)
        if len(self.recent) > 30:
            self.recent_bans.subtract(self.recent.popleft())

    def features(self, patch, teams, players, first, prefix, series_bans, pool):
        order = schedule(first)
        i = len(prefix)
        actor, kind = order[i]
        if kind != "ban":
            raise ValueError("Expected a ban")
        opp, phase = 1 - actor, int(i >= 12)
        picks = [[c for c, k in zip(prefix, order) if k == (s, "pick")] for s in (actor, opp)]
        own, enemy = teams[actor], teams[opp]
        rows = []
        for c in pool:
            vals = [self.count[(*k, c)] for k in [
                ("ban",), ("phase", phase), ("slot", i), ("patch", patch),
                ("patch_phase", patch, phase), ("team", own), ("target", enemy),
                ("team_phase", own, phase), ("target_phase", enemy, phase),
                ("side", actor), ("pick",), ("picked", patch)]]
            vals.extend([self.recent_bans[c], series_bans[own, c], series_bans[enemy, c]])
            for s in (opp, actor):
                usage = [self.players[p, c] for p in players[s]]
                vals.extend([max(usage), sum(usage)])
            users = self.users.get(c, set())
            overlap = []
            for group in picks:
                overlap.append(max((len(users & self.users.get(a, set())) /
                                    ((len(users)+2)*(len(self.users.get(a, set()))+2))**.5
                                    for a in group), default=0.))
            rows.append([log1p(v) for v in vals] + overlap + [phase, i, int(first == SIDES[actor])])
        return rows


def fit(x, y):
    if len(set(y)) != 2:
        raise ValueError("Insufficient historical ban labels")
    model = HistGradientBoostingClassifier(max_iter=85, max_leaf_nodes=12, min_samples_leaf=40,
                                            l2_regularization=2., early_stopping=False, random_state=42)
    return model.fit(np.asarray(x, dtype=np.float32), y)


def earlier(teams, games):
    bans, locks = Counter(), set()
    for game in games:
        actions = game["actions"]
        if len(actions) != 20 or len(set(actions)) != 20:
            raise ValueError("Expected a full previous game")
        for c, (s, kind) in zip(actions, schedule(game["first"])):
            if kind == "pick":
                locks.add(c)
            else:
                bans[game.get("teams", teams)[s], c] += 1
    return bans, locks


def recommend(model, history, request):
    state = dict(request)
    prefix = state.pop("actions")
    cutoff = pd.Timestamp(state.pop("as_of"))
    sid = state.pop("series_id", None)
    teams = [state[s+"_team"] for s in SIDES]
    players = [state[s+"_players"] for s in SIDES]
    bans, locks = earlier(teams, state.pop("previous_games", []))
    locks.update(state.pop("prior_picks", []))
    if len(prefix) >= 20 or len(set(prefix)) != len(prefix) or locks.intersection(prefix):
        raise ValueError("Invalid BP prefix")
    if any(len(p) != 5 for p in players) or len(set(sum(players, []))) != 10 or teams[0] == teams[1]:
        raise ValueError("Invalid roster")
    actor, kind = schedule(state["first"])[len(prefix)]
    if kind == "pick":
        v3 = DualPick(replay.teams, replay.players, as_of=cutoff, series_id=sid)
        return Draft(v3, prior_picks=locks, **state).recommend(prefix)
    pool = sorted(set(state.get("candidates", history.champs)) - locks - set(prefix))
    if not pool:
        raise ValueError("No legal bans")
    x = history.features(state["patch"], teams, players, state["first"], prefix, bans, pool)
    scores = model.predict_proba(x)[:, 1]
    return dict(action="ban", side=SIDES[actor], step=len(prefix)+1, recommendations=[
        dict(champion_id=pool[j], ban_score=float(scores[j])) for j in np.argsort(-scores, kind="stable")[:5]])


def load_feed(sid):
    raw = replay.raw
    path = replay.paths.source / "lol" / f"events_{sid}_grid.jsonl.zst"
    actions, checks = check_states(sid, parse_feed(path, sid)[0], *[
        raw[k].loc[raw[k].series_id.eq(sid) & raw[k].title.eq("lol")] for k in ("games", "rosters")])
    if not checks or any(c["status"] != "PASS" for c in checks):
        return None
    frame = pd.DataFrame(actions, columns=ACTION_COLUMNS)
    return frame if standard(frame) else None


def standard(frame):
    if frame.empty:
        return False
    for _, group in frame.groupby("game_key"):
        g = group.sort_values("action_order")
        teams = list(dict.fromkeys(g.team_id))
        if len(teams) != 2 or g.action_order.nunique() != 20 or g.champion_id.nunique() != 20:
            return False
        if list(zip(g.team_id, g.action_type)) != [(teams[i], action) for i, action in schedule("blue")]:
            return False
    return True


def training_boundary(groups, held):
    return min(groups[s].started_at.min() for s in held) - pd.Timedelta(hours=6) if held else None


def training_eligible(roster, freeze):
    return freeze is None or roster.started_at.max() < freeze


def walk(players, actions, ids, held):
    """Freeze labels before evaluation. Update counts only with available history."""
    hist = History()
    groups = {s: g for s, g in players.groupby("series_id")}
    ends = players.groupby("series_id").started_at.max().sort_values()
    pending = deque(ends.items())
    events = {k: g.sort_values("action_order") for k, g in actions.groupby("game_key")}
    x, y, queries, known = [], [], [], {}
    model = None
    freeze = training_boundary(groups, held)

    def advance(time):
        while pending and pending[0][1] < time - pd.Timedelta(hours=6):
            sid, _ = pending.popleft()
            hist.add_roster(groups[sid])
            for game in known.get(sid, []):
                hist.observe(*game)

    for sid in ids:
        roster = groups[sid]
        advance(roster.started_at.min())
        if sid in held and model is None:
            model = fit(x, y)
        train_eligible = training_eligible(roster, freeze)
        previous = []
        known[sid] = []
        for number, g in roster.groupby("game_number"):
            frame = events[g.game_key.iloc[0]]
            if len(frame) != 20 or frame.action_order.nunique() != 20 or frame.champion_id.nunique() != 20:
                raise ValueError(f"Invalid draft {sid}")
            teams = [g.loc[g.side == s, "team_id"].iloc[0] for s in SIDES]
            lineups = [g.loc[g.side == s, "player_id"].tolist() for s in SIDES]
            first = SIDES[teams.index(frame.team_id.iloc[0])]
            patch = g.patch.iloc[0]
            bans, locks = earlier(teams, previous)
            prefix = []
            for i, (row, (actor, kind)) in enumerate(zip(frame.itertuples(), schedule(first))):
                if row.team_id != teams[actor] or row.action_type != kind:
                    raise ValueError(f"Unexpected order {sid} {i}")
                if kind == "ban":
                    pool = sorted(hist.champs - locks - set(prefix))
                    features = hist.features(patch, teams, lineups, first, prefix, bans, pool)
                    if sid in held:
                        queries.append((i+1, number, pool, features, row.champion_id))
                    elif train_eligible and model is None and row.champion_id in pool:
                        x.extend(features)
                        y.extend(c == row.champion_id for c in pool)
                prefix.append(row.champion_id)
            previous.append(dict(first=first, teams=teams, actions=prefix))
            known[sid].append((patch, teams, first, prefix))
    if model is None:
        model = fit(x, y)
    if not queries:
        return model, hist, advance
    probs = model.predict_proba(np.asarray([v for q in queries for v in q[3]], dtype=np.float32))[:, 1]
    offset, rows = 0, []
    for step, number, pool, features, target in queries:
        order = np.argsort(-probs[offset:offset+len(pool)], kind="stable")
        offset += len(pool)
        rank = replay.rank([pool[j] for j in order], target)
        rows.append((step, rank or len(pool)+1, rank is not None, number))
    return dict(train_bans=sum(y), test_series=len(held), metrics=report(rows))


@threadpool_limits.wrap(limits=1)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["recommend", "replay"])
    parser.add_argument("request", nargs="?", type=Path)
    parser.add_argument("--train", type=int, default=80)
    parser.add_argument("--latest", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    replay.init()
    players = replay.players
    index = players.groupby("series_id").started_at.min().sort_values(kind="stable")
    held = set()
    if min(args.train, args.latest, args.workers) < 1:
        parser.error("Use positive counts")
    if args.mode == "replay":
        ids = index.tail(args.train + args.latest).index
        held = set(ids[-args.latest:])
    else:
        if not args.request:
            parser.error("Supply request.json")
        request = json.loads(args.request.read_text())
        cutoff = pd.Timestamp(request["as_of"])
        ends = players.groupby("series_id").started_at.max()
        ids = index.loc[ends.reindex(index.index) < cutoff-pd.Timedelta(hours=6)].drop(
            request.get("series_id", ""), errors="ignore").tail(args.train).index
        players = players.loc[players.series_id.ne(request.get("series_id", ""))]
    with ProcessPoolExecutor(args.workers, initializer=replay.init) as executor:
        frames = list(executor.map(load_feed, ids))
    rejected = {s for s, f in zip(ids, frames) if f is None}
    if rejected & held:
        raise ValueError("Cannot silently drop evaluation feeds")
    valid = [s for s in ids if s not in rejected]
    result = walk(players, pd.concat(frames), valid, held)
    if held:
        result.update(training_series=len(valid)-len(held), excluded_training_series=len(rejected))
    if not held:
        model, hist, advance = result
        advance(cutoff)
        result = recommend(model, hist, request)
    print(json.dumps(result, indent=2, default=int))


if __name__ == "__main__":
    main()
