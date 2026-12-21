"""P3 paired ablations and experimental dual modes. Reports remain local."""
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
from .full_draft import Draft, SIDES, schedule, assign
from scipy.special import softmax
from copy import deepcopy


def legal_pool(champs, prefix, locks):
    return sorted(set(champs) - set(prefix) - set(locks))


def ordered_examples(players, frames, phase=None):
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
                if kind == "pick" and (phase is None or phase == int(len(prefix) >= 16)):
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
                if kind == "pick":
                    picks[actor].append(row.champion_id)
                prefix.append(row.champion_id)
            locks.update(picks[0] + picks[1])
    return x, y


def fit_ordered(players, frames, phase=None):
    x, y = ordered_examples(players, frames, phase)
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


def release(history, pending, start):
    """Never publish a series until its conservative completion boundary."""
    keep = []
    for end, roster, games in pending:
        if end < start - pd.Timedelta(hours=6):
            history.add_roster(roster)
            for game in games:
                history.observe(*game)
        else:
            keep.append((end, roster, games))
    return keep


def strategic(draft, prefix, ban, history, series_bans, first, samples, seed, *, denial_weight=.15, win_weight=2., mode="strategy"):
    if mode not in ("prediction", "strategy"):
        raise ValueError("Unknown mode")
    if mode == "prediction":
        denial_weight = win_weight = 0.
    """Behavior shortlist plus simulated win and opponent demand."""
    step = len(prefix)
    if step >= 20 or len(set(prefix)) != step or set(prefix) & draft.locked:
        raise ValueError("Invalid prefix")
    actor, kind = draft.steps[step]
    chosen = [[c for c, k in zip(prefix, draft.steps) if k == (t, "pick")]
              for t in range(2)]
    if any(c not in draft.index for group in chosen for c in group):
        # Preserve the existing neutral fallback for unseen public picks.
        return draft.recommend(prefix, samples=samples, seed=seed)["recommendations"]
    pool = legal_pool(draft.champs, prefix, draft.locked)
    mask = np.array([c in pool for c in draft.champs])
    if mask.sum() < 20-step:
        raise ValueError("Insufficient legal champions")
    scores = [draft.affinity(t, chosen[t], chosen[1-t]) for t in range(2)]
    picks = [[draft.index[c] for c in group] for group in chosen]
    demand = []
    for t in range(2):
        free = [p for p in range(5) if p not in assign(scores[t], picks[t])]
        demand.append(softmax(np.where(mask, scores[t][free], -np.inf), axis=1).mean(axis=0)
                      if free else np.zeros(len(mask)))
    deny = np.log1p(demand[1-actor] * mask.sum())
    if kind == "ban":
        x = history.features(draft.patch, draft.teams, draft.players, first, prefix, series_bans, pool)
        prob = np.clip(ban.predict_proba(x)[:,1], 1e-8, 1-1e-8)
        utility = np.full(len(mask), -np.inf)
        utility[[draft.index[c] for c in pool]] = np.log(prob/(1-prob))
    else:
        utility = np.log(demand[actor]+1e-30)
    # Fixed, predeclared weights; no tuning on the evaluation window.
    behavior = utility.copy()
    utility = utility + denial_weight * deny
    order = np.argsort(-np.where(mask, utility, -np.inf), kind="stable")[:min(12, len(pool))]
    wins = (draft.rollout(picks, scores, mask, step, order, samples if step < 19 else 1, seed)
            if win_weight else [None]*len(order))
    rows = [dict(champion_id=draft.champs[j], projected_win=None if w is None else float(w),
                 denial_proxy=float(deny[j]), behavior_score=float(behavior[j]),
                 denial_contribution=float(denial_weight*deny[j]),
                 win_contribution=float(win_weight*(w-.5)) if w is not None else 0.,
                 score=float(utility[j]+(win_weight*(w-.5) if w is not None else 0.)))
            for j,w in zip(order,wins)]
    return sorted(rows, key=lambda r: (-r["score"],r["champion_id"]))[:5]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=int, default=80)
    p.add_argument("--latest", type=int, default=50)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--test-after", help="UTC timestamp after all previously inspected data; requires new series")
    a = p.parse_args()
    if min(a.train, a.latest, a.samples) < 1:
        p.error("Positive counts required")
    subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q", "-rs"], check=True)
    replay.init()
    players, teams = replay.players, replay.teams
    index = players.groupby("series_id").started_at.min().sort_values(kind="stable")
    eligible = index[index > pd.Timestamp(a.test_after, tz="UTC")] if a.test_after else index
    if len(eligible) < a.latest:
        raise ValueError("Not enough evaluation series")
    held = eligible.tail(a.latest)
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
    choice = fit_ordered(train, frames)
    phases = [fit_ordered(train, frames, phase=i) for i in range(2)]
    ban, history, advance = ban_model.walk(train, pd.concat(list(frames.values())),
                                          list(frames), set())
    advance(held.min())
    frozen = deepcopy(history)
    pending = []
    rows = []
    for sid in held.index:
        pending = release(history, pending, held[sid])
        observed = []
        frame = ban_model.load_feed(sid)
        if frame is None:
            raise ValueError("Invalid held feed")
        group = players[players.series_id == sid]
        if set(frame.game_key) != set(group.game_key):
            raise ValueError("Incomplete held series")
        models = [DualPick(teams, players, as_of=held[sid], series_id=sid, choice=c)
                  for c in (choice, phases[0], phases[1])]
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
                old = hybrid(drafts[0], prefix, ban, frozen, bans, first, a.samples, 42+i)
                phase = drafts[1+int(i >= 16)]
                def run(draft, **kw):
                    return strategic(draft, prefix, ban, history, bans, first, a.samples, 42+i, **kw)
                new = run(phase)
                variants = {
                    "p2": new,
                    "mixed": old if kind == "pick" else new,
                    "no_phase": run(drafts[0]),
                    "no_denial": run(phase, denial_weight=0.),
                    "no_win": run(phase, win_weight=0.),
                    "prediction": run(phase, mode="prediction"),
                    "frozen_history": strategic(phase, prefix, ban, frozen, bans, first, a.samples, 42+i) if kind == "ban" else new,
                }
                def rank(items):
                    return next((j for j,r in enumerate(items,1)
                                 if r["champion_id"] == row.champion_id), 6)
                rows.append(dict(id=(str(sid), str(row.game_key), i), kind=kind,
                                 before=rank(old), ranks={k:rank(v) for k,v in variants.items()}))
                prefix.append(row.champion_id)
            previous.append(dict(first=first, teams=ts, actions=prefix))
            locks.update(g.loc[g.action_type == "pick", "champion_id"])
            observed.append((roster.patch.iloc[0], ts, first, prefix))
        pending.append((group.started_at.max(), group, observed))
        print("Completed series", len({r["id"][0] for r in rows}), flush=True)
    result = dict(settings=vars(a), training_feeds=len(frames),
                  comparisons={k:paired_summary([dict(r, after=r["ranks"][k]) for r in rows]) for k in rows[0]["ranks"]},
                  limitation="Fixed strategic weights; six-hour completion proxy; historical co-occurrence not causal synergy; independent only if test-after is beyond all previously inspected data; no BO5 strategy evaluation.")
    out = replay.paths.output / "reports" / "p3_audit"
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(result, indent=2))
    (out / "decisions.json").write_text(json.dumps(rows))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
