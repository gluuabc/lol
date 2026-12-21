"""P4 frozen candidate validation; reports remain local."""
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


from .p3_audit import fit_ordered, hybrid, release, strategic, paired_summary
from .p4_coach import recommend, cluster_interval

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
    eligible = index[index > pd.to_datetime(a.test_after, utc=True)] if a.test_after else index
    if len(eligible) < a.latest:
        raise ValueError("Not enough evaluation series")
    held = eligible.head(a.latest) if a.test_after else eligible.tail(a.latest)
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
                variants = {
                    mode: recommend(drafts[0], phase, prefix, ban, history, bans, first,
                                    a.samples, 42+i, mode=mode)["recommendations"]
                    for mode in ("prediction", "strategy", "candidate")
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
                  intervals={k:{kind:cluster_interval(rows,k,kind) for kind in ("overall","pick","ban")} for k in rows[0]["ranks"]},
                  evaluation="prospective only if supplied cutoff excludes all inspected data" if a.test_after else "development",
                  limitation="Fixed strategic weights; six-hour completion proxy; historical co-occurrence not causal synergy; independent only if test-after is beyond all previously inspected data; no BO5 strategy evaluation.")
    out = replay.paths.output / "reports" / "p4_audit"
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(result, indent=2))
    (out / "decisions.json").write_text(json.dumps(rows))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
