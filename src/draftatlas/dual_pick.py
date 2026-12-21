"""V3 coach: estimate choice independently from V2 lineup win probability.

PYTHONPATH=src python -m draftatlas.dual_pick replay --latest 50
PYTHONPATH=src python -m draftatlas.dual_pick recommend request.json

Request uses last_pick schema. Supply tournament-eligible candidates or omit
to use all previously seen champions. Add prior_picks for full Fearless.
No match records, parameters or reports should be committed.
"""
import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import json
from math import log1p
from pathlib import Path
import random

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

from . import replay
from .config import Paths
from .context_pick import ContextPick
from .events import ACTION_COLUMNS, check_states, parse_feed
from .io import parquet


class Tendencies:
    """Counts available before a series. No wins enter the choice model."""
    def __init__(self):
        self.total = Counter()
        self.recent = deque(maxlen=600)
        self.recent_counts = Counter()
        self.patch = Counter()
        self.team = Counter()
        self.personal = defaultdict(Counter)
        self.last = defaultdict(lambda: deque(maxlen=20))
        self.ally = Counter()
        self.enemy = Counter()
        self.people = defaultdict(set)

    def observe(self, game):
        for player, team, patch, c in game:
            self.total[c] += 1
            if len(self.recent) == self.recent.maxlen:
                self.recent_counts[self.recent[0]] -= 1
            self.recent.append(c)
            self.recent_counts[c] += 1
            self.patch[patch, c] += 1
            self.team[team, c] += 1
            self.personal[player][c] += 1
            self.last[player].append(c)
            self.people[c].add(player)
            for _, other, _, champ in game:
                if champ != c:
                    (self.ally if team == other else self.enemy)[c, champ] += 1

    def features(self, player, team, patch, allies, enemies, c):
        # Overlap between historical users proxies for positional compatibility.
        users = self.people[c]
        def similarity(a):
            group = self.people[a]
            return len(users & group) / ((len(users) + 2) * (len(group) + 2)) ** .5
        recent = list(self.last[player])
        related = [similarity(a) for a in set(recent) if a != c]
        return [log1p(self.personal[player][c]), log1p(recent.count(c)),
                log1p(self.total[c]), log1p(self.patch[patch, c]),
                log1p(self.recent_counts[c]), log1p(self.team[team, c]),
                max(related, default=0), sum(related) / max(len(related), 1),
                max((similarity(a) for a in allies), default=0),
                max((similarity(a) for a in enemies), default=0),
                sum(log1p(self.ally[c, a]) for a in allies),
                sum(log1p(self.enemy[c, a]) for a in enemies)]


def series_games(players):
    columns = ["player_id", "team_id", "patch", "champion_id"]
    for _, frame in players.sort_values(["started_at", "game_key", "player_id"]).groupby("series_id", sort=False):
        yield frame.started_at.min(), frame.started_at.max(), [
            list(g[columns].itertuples(index=False, name=None))
            for _, g in frame.groupby("game_key", sort=False)]


def choice_examples(players):
    """Train roster-only choice priors without observing future draft actions.

    Roster tables lack action order. Use empty context rather than inventing
    an order or conditioning on final lineups. Live context remains available
    to the separate win model.
    """
    rng = random.Random(42)
    h = Tendencies()
    pending, x, y = [], [], []
    for start, end, games in series_games(players):
        keep = []
        for finish, batch in pending:
            if finish < start - pd.Timedelta(hours=6):
                for g in batch:
                    h.observe(g)
            else:
                keep.append((finish, batch))
        pending = keep + [(end, games)]
        for game in games:
            for player, team, patch, actual in game:
                if not h.total[actual]:
                    continue
                available = sorted(set(h.total) - {actual})
                if len(available) < 12:
                    continue
                allies, enemies = [], []
                for c in [actual, *rng.sample(available, 12)]:
                    x.append(h.features(player, team, patch, allies, enemies, c))
                    y.append(c == actual)
    if not x:
        raise ValueError("Insufficient pre-evaluation pick history")
    return x, y


def fit_choice(players):
    x, y = choice_examples(players)
    return LogisticRegression(C=.5, max_iter=500, random_state=42).fit(x, y)


def past(players, cutoff, sid=None):
    end = players.groupby("series_id").started_at.transform("max")
    return players.loc[(end < cutoff) & players.series_id.ne(sid)]


class DualPick:
    def __init__(self, teams, players, *, as_of, series_id=None, choice=None):
        cutoff = pd.Timestamp(as_of) - pd.Timedelta(hours=6)
        self.win = ContextPick(teams, players, as_of=as_of, series_id=series_id)
        history = past(players, cutoff, series_id)
        self.choice = choice if choice is not None else fit_choice(history)
        self.h = Tendencies()
        for _, _, games in series_games(history):
            for game in games:
                self.h.observe(game)

    def recommend(self, *, prior_picks=(), candidates=None, top_k=5, **state):
        if type(top_k) is not int or top_k <= 0:
            raise ValueError("Expected positive top_k")
        if candidates is None:
            candidates = sorted(self.win.history.names)
        if not isinstance(candidates, list) or not isinstance(prior_picks, (list, tuple)):
            raise ValueError("Expected ID lists")
        pool = sorted(set(candidates) - set(prior_picks))
        result = self.win.recommend(**state, candidates=pool, top_k=max(1, len(pool)))
        side, player = result["side"], result["player_id"]
        allies = [c for c in state[side].values() if c is not None]
        enemies = list(state["red" if side == "blue" else "blue"].values())
        rows = result["recommendations"]
        x = [self.h.features(player, state[side + "_team"], state["patch"], allies, enemies,
                             r["champion_id"]) for r in rows]
        logits = self.choice.decision_function(x)
        for r, logit, share in zip(rows, logits, softmax(logits)):
            # A 10 percentage point win advantage offsets 0.2 choice logit.
            # Normalized choice weights are relative preferences, not calibrated.
            r["choice_share"] = float(share)
            r["dual_score"] = float(logit + 2 * (r["win_probability"] - .5))
        rows.sort(key=lambda r: (-r["dual_score"], r["champion_id"]))
        result["recommendations"] = rows[:top_k]
        return result


def ranks(rows, actual):
    short = [r for r in rows if r["player_games"] and r["patch_games"]]
    def position(items, key):
        order = sorted(items, key=lambda r: (-r[key], r["champion_id"]))
        return replay.rank([r["champion_id"] for r in order], actual)
    return {"v2": position(short, "win_probability"), "choice_short": position(short, "choice_share"),
            "dual_short": position(short, "dual_score"), "win_wide": position(rows, "win_probability"),
            "choice": position(rows, "choice_share"), "dual": position(rows, "dual_score")}


def run_series(job):
    sid, choice = job
    raw = replay.raw
    path = replay.paths.source / "lol" / f"events_{sid}_grid.jsonl.zst"
    sessions = parse_feed(path, sid)[0]
    actions, checks = check_states(sid, sessions, *[
        raw[k].loc[raw[k].series_id.eq(sid) & raw[k].title.eq("lol")] for k in ("games", "rosters")])
    if not checks or any(c["status"] != "PASS" for c in checks):
        raise ValueError(f"Invalid feed {sid}")
    actual = pd.DataFrame(actions, columns=ACTION_COLUMNS)
    group = replay.players.loc[replay.players.series_id == sid]
    if set(actual.game_key) != set(group.game_key):
        raise ValueError("Incomplete series")
    model = DualPick(replay.teams, replay.players, as_of=group.started_at.min(), series_id=sid, choice=choice)
    results, prior = [], set()
    for number, frame in actual.groupby("game_number", sort=True):
        roster = group.loc[group.game_key == frame.game_key.iloc[0]]
        check = replay.score(model.win, roster, frame, prior)
        last = frame.sort_values("action_order").iloc[-1]
        state = {"patch": roster.patch.iloc[0], "bans": frame.loc[frame.action_type == "ban", "champion_id"].tolist()}
        for side in ("blue", "red"):
            part = roster.loc[roster.side == side]
            state[side + "_team"] = part.team_id.iloc[0]
            state[side] = {r.player_id: None if r.champion_id == last.champion_id else r.champion_id
                           for r in part.itertuples()}
        rows = model.recommend(**state, prior_picks=sorted(prior), top_k=len(model.h.total))["recommendations"]
        result = ranks(rows, last.champion_id)
        if result["v2"] != check["shortlist"] or result["win_wide"] != check["wide"]:
            raise ValueError("V2 replay mismatch")
        result.update(game=int(number), frequency=check["frequency"])
        results.append(result)
        prior.update(frame.loc[frame.action_type == "pick", "champion_id"])
    return results


def summary(rows):
    if not rows:
        return {}
    return {"games": len(rows), **{k: {f"top{n}": sum(r[k] is not None and r[k] <= n for r in rows)
                                      for n in (1, 3, 5)} for k in rows[0] if k != "game"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["recommend", "replay"])
    parser.add_argument("request", nargs="?", type=Path)
    parser.add_argument("--latest", type=int, default=50)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    teams, players = (parquet(Paths.load().output, name) for name in ("team_game", "player_game"))
    if args.mode == "recommend":
        if not args.request:
            parser.error("Supply request.json")
        state = json.loads(args.request.read_text())
        model = DualPick(teams, players, as_of=state.pop("as_of"), series_id=state.pop("series_id", None))
        result = model.recommend(**state)
    else:
        if args.latest < 1 or args.workers < 1:
            parser.error("Expected positive counts")
        index = teams.groupby("series_id").started_at.min().sort_values(kind="stable").tail(args.latest)
        # Freeze choice coefficients before the first evaluation series.
        choice = fit_choice(past(players, index.min() - pd.Timedelta(hours=6)))
        with ProcessPoolExecutor(args.workers, initializer=replay.init) as pool:
            batches = pool.map(run_series, [(sid, choice) for sid in index.index])
            rows = [r for batch in batches for r in batch]
        result = dict(series=len(index), all_games=summary(rows), first=summary([r for r in rows if r["game"] == 1]),
                      later=summary([r for r in rows if r["game"] > 1]))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
