"""Local experimental P1 evaluation; never commit generated reports."""
import argparse
from collections import Counter
import json
import random
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import replay, ban_model
from .dual_pick import DualPick, Tendencies, fit_choice, past, series_games
from .full_draft import Draft, SIDES, schedule


def legal_pool(champs, prefix, locks):
    return sorted(set(champs) - set(prefix) - set(locks))


def ordered_examples(players, frames):
    """Only completed earlier series populate history; current target is label only."""
    rng = random.Random(42)
    h = Tendencies()
    pending = []
    x, y = [], []
    groups = sorted(players.groupby("series_id"), key=lambda item: item[1].started_at.min())
    for sid, group in groups:
        start = group.started_at.min()
        keep = []
        for end, games in pending:
            if end < start - pd.Timedelta(hours=6):
                for game in games:
                    h.observe(game)
            else:
                keep.append((end, games))
        pending = keep + [(group.started_at.max(), next(series_games(group))[2])]
        if sid not in frames:
            continue
        locks = set()
        for number, frame in frames[sid].groupby("game_number", sort=True):
            frame = frame.sort_values("action_order")
            roster = group[group.game_key == frame.game_key.iloc[0]]
            teams = [roster.loc[roster.side == s, "team_id"].iloc[0] for s in SIDES]
            first = SIDES[teams.index(frame.team_id.iloc[0])]
            prefix, picks = [], [[], []]
            for row, (actor, kind) in zip(frame.itertuples(), schedule(first)):
                if row.team_id != teams[actor] or row.action_type != kind:
                    raise ValueError("Unexpected draft order")
                if kind == "pick":
                    pool = legal_pool(h.total, prefix, locks)
                    target = row.champion_id
                    if target in pool:
                        # Final assignment identifies the supervised player label,
                        # never the other current-game champion assignments.
                        player = roster.loc[roster.champion_id == target, "player_id"].item()
                        negatives = [c for c in pool if c != target]
                        for c in [target] + rng.sample(negatives, min(12, len(negatives))):
                            x.append(h.features(player, teams[actor], roster.patch.iloc[0],
                                                picks[actor], picks[1-actor], c))
                            y.append(c == target)
                    picks[actor].append(target)
                prefix.append(row.champion_id)
            locks.update(picks[0] + picks[1])
    return x, y


def fit_ordered(players, frames):
    x, y = ordered_examples(players, frames)
    if len(set(y)) != 2:
        raise ValueError("Insufficient ordered training labels")
    return LogisticRegression(C=.5, max_iter=500, random_state=42).fit(x, y)


def hybrid(draft, prefix, model, history, series_bans, first, samples, seed):
    actor, kind = draft.steps[len(prefix)]
    if kind == "pick":
        return draft.recommend(prefix, samples=samples, seed=seed)["recommendations"]
    pool = legal_pool(draft.champs, prefix, draft.locked)
    features = history.features(draft.patch, draft.teams, draft.players, first,
                                prefix, series_bans, pool)
    scores = model.predict_proba(features)[:, 1]
    return [dict(champion_id=pool[j], ban_score=float(scores[j]))
            for j in np.argsort(-scores, kind="stable")[:5]]


def paired_summary(rows):
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate decision IDs")
    result = {}
    for kind in ("overall", "pick", "ban"):
        subset = [r for r in rows if kind == "overall" or r["kind"] == kind]
        if not subset:
            raise ValueError("Empty evaluation subset")
        result[kind] = {"n": len(subset)}
        for k in (1, 3, 5):
            b = sum(r["before"] <= k for r in subset)
            a = sum(r["after"] <= k for r in subset)
            result[kind][f"top{k}"] = dict(before=100*b/len(subset),
                after=100*a/len(subset), delta_pp=100*(a-b)/len(subset))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=int, default=80)
    p.add_argument("--latest", type=int, default=50)
    p.add_argument("--samples", type=int, default=8)
    a = p.parse_args()
    if min(a.train, a.latest, a.samples) < 1:
        p.error("Positive counts required")
    subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q", "-rs"], check=True)
    replay.init()
    players, teams = replay.players, replay.teams
    index = players.groupby("series_id").started_at.min().sort_values(kind="stable")
    held = index.tail(a.latest)
    cutoff = held.min() - pd.Timedelta(hours=6)
    train = past(players, cutoff)
    ids = train.groupby("series_id").started_at.min().sort_values().tail(a.train).index
    frames = {}
    for sid in ids:
        frame = ban_model.load_feed(sid)
        if frame is not None:
            frames[sid] = frame
    if not frames:
        raise ValueError("No valid training feeds")
    baseline = fit_choice(train)
    choice = fit_ordered(train, frames)
    ban, history, advance = ban_model.walk(train, pd.concat(list(frames.values())),
                                          list(frames), set())
    advance(held.min())
    rows = []
    for sid in held.index:
        frame = ban_model.load_feed(sid)
        if frame is None:
            raise ValueError("Invalid held feed")
        group = players[players.series_id == sid]
        if set(frame.game_key) != set(group.game_key):
            raise ValueError("Incomplete held series")
        models = [DualPick(teams, players, as_of=held[sid], series_id=sid, choice=c)
                  for c in (baseline, choice)]
        locks, previous = set(), []
        for number, g in frame.groupby("game_number", sort=True):
            if number != len(previous)+1:
                raise ValueError("Missing prior game")
            g = g.sort_values("action_order")
            roster = group[group.game_key == g.game_key.iloc[0]]
            ts = [roster.loc[roster.side == s, "team_id"].iloc[0] for s in SIDES]
            first = SIDES[ts.index(g.team_id.iloc[0])]
            kwargs = dict(patch=roster.patch.iloc[0], first=first, prior_picks=locks,
                **{s+"_team": ts[i] for i,s in enumerate(SIDES)},
                **{s+"_players": roster.loc[roster.side == s, "player_id"].tolist() for s in SIDES})
            drafts = [Draft(m, **kwargs) for m in models]
            bans, _ = ban_model.earlier(ts, previous)
            prefix = []
            for i, row in enumerate(g.itertuples()):
                actor, kind = schedule(first)[i]
                if row.team_id != ts[actor] or row.action_type != kind:
                    raise ValueError("Unexpected held order")
                old = drafts[0].recommend(prefix, samples=a.samples, seed=42+i)["recommendations"]
                new = hybrid(drafts[1], prefix, ban, history, bans, first, a.samples, 42+i)
                def rank(items):
                    return next((j for j,r in enumerate(items,1)
                                 if r["champion_id"] == row.champion_id), 6)
                rows.append(dict(id=(str(sid), str(row.game_key), i), kind=kind,
                                 before=rank(old), after=rank(new)))
                prefix.append(row.champion_id)
            previous.append(dict(first=first, teams=ts, actions=prefix))
            locks.update(g.loc[g.action_type == "pick", "champion_id"])
        print("Completed series", len({r["id"][0] for r in rows}), flush=True)
    result = dict(settings=vars(a), training_feeds=len(frames),
                  comparisons=paired_summary(rows),
                  limitation="Experimental behavior-first bans; frozen ban history; previously inspected evaluation window; not BO5 strategy evaluation.")
    out = replay.paths.output / "reports" / "p1_audit"
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
