"""Team-local historical final-pick replay. Use python -m draftatlas.replay --help.

Requires the cleaned tables and matching local starter. No raw feeds or
derived data belong in Git. This is a conditional ranking test: we know
the final player assignments and hide the actual last champion. The first
game is the clean single-game comparison. Later games assume full Fearless
when --fearless is supplied. Never infer eligibility from the hidden pick.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from collections import Counter

import pandas as pd

from .config import Paths
from .context_pick import ContextPick
from .events import ACTION_COLUMNS, check_states, parse_feed
from .io import inputs, parquet


def rank(order, target):
    return order.index(target) + 1 if target in order else None


def score(model, roster, actions, prior):
    ordered = actions.sort_values("action_order")
    last = ordered.iloc[-1]
    if (len(ordered) != 20 or last.action_type != "pick" or ordered.action_order.nunique() != 20
            or ordered.champion_id.nunique() != 20 or not ordered.champion_id.all()):
        raise ValueError("invalid draft")
    picks = ordered.loc[ordered.action_type == "pick"]
    if set(zip(picks.team_id, picks.champion_id)) != set(zip(roster.team_id, roster.champion_id)):
        raise ValueError("roster mismatch")
    target = last.champion_id
    hidden = roster.loc[roster.champion_id == target].iloc[0]
    state = dict(patch=hidden.patch, bans=ordered.loc[ordered.action_type == "ban", "champion_id"].tolist())
    for side in ("blue", "red"):
        group = roster.loc[roster.side == side]
        state[side + "_team"] = group.team_id.iloc[0]
        state[side] = dict(zip(group.player_id, group.champion_id))
    state[hidden.side][hidden.player_id] = None
    h = model.history
    # Rank once: a candidate's probability is independent of the shortlist.
    pool = sorted(c for c in h.names if c not in prior and c not in set(ordered.iloc[:-1].champion_id))
    rows = model.recommend(**state, candidates=pool, top_k=len(pool))["recommendations"] if pool else []
    full = [r["champion_id"] for r in rows]
    patch = [r["champion_id"] for r in rows if r["patch_games"]]
    short = [r["champion_id"] for r in rows if r["patch_games"] and r["player_games"]]
    common = sorted(short, key=lambda c: (-h.n[hidden.player_id, c], -h.n[hidden.patch, c, "patch"], c))
    return dict(series=last.series_id, game=int(last.game_number), side=hidden.side,
                shortlist=rank(short, target), frequency=rank(common, target),
                patch=rank(patch, target), wide=rank(full, target), size=len(short),
                seen_player=h.n[hidden.player_id, target] > 0, seen_patch=h.n[hidden.patch, target, "patch"] > 0)


def init():
    global paths, raw, teams, players
    paths = Paths.load()
    raw = inputs(paths.source)
    teams, players = (parquet(paths.output, name) for name in ("team_game", "player_game"))


def series_replay(job):
    sid, fearless = job
    path = paths.source / "lol" / f"events_{sid}_grid.jsonl.zst"
    if not path.is_file():
        return [], "missing"
    sessions = parse_feed(path, sid)[0]
    actions, checks = check_states(sid, sessions, *[
        raw[k].loc[raw[k].series_id.eq(sid) & raw[k].title.eq("lol")] for k in ("games", "rosters")])
    if not checks or any(c["status"] != "PASS" for c in checks):
        return [], "validation"
    actual = pd.DataFrame(actions, columns=ACTION_COLUMNS)
    group = players.loc[players.series_id == sid]
    if set(actual.game_key) != set(group.game_key):
        return [], "incomplete"
    # ContextPick applies the six-hour completion embargo itself.
    model = ContextPick(teams, players, as_of=group.started_at.min(), series_id=sid)
    rows, prior = [], set()
    for _, frame in actual.groupby("game_number", sort=True):
        roster = group.loc[group.game_key == frame.game_key.iloc[0]]
        try:
            rows.append(score(model, roster, frame, prior))
        except ValueError as exc:
            return [], str(exc)
        if fearless:
            prior.update(frame.loc[frame.action_type == "pick", "champion_id"])
    return rows, "ok"


def summary(rows):
    result = {"games": len(rows)}
    if not rows:
        return result
    for key in ("shortlist", "frequency", "patch", "wide"):
        ranks = [r[key] for r in rows if r[key] is not None]
        result[key] = {"covered": len(ranks), **{f"top{k}": sum(i <= k for i in ranks) for k in (1, 3, 5)}}
    result.update(empty=sum(r["size"] == 0 for r in rows), small=sum(r["size"] <= 5 for r in rows),
                  median_pool=float(pd.Series([r["size"] for r in rows]).median()),
                  unseen_player=sum(not r["seen_player"] for r in rows),
                  unseen_patch=sum(not r["seen_patch"] for r in rows))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latest", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--fearless", action="store_true")
    args = parser.parse_args()
    if args.latest < 1 or args.workers < 1:
        parser.error("Expected positive counts")
    index = parquet(Paths.load().output, "team_game").groupby("series_id").started_at.min()
    jobs = [(sid, args.fearless) for sid in index.sort_values(kind="stable").tail(args.latest).index]
    rows, statuses = [], Counter()
    with ProcessPoolExecutor(args.workers, initializer=init) as executor:
        for batch, status in executor.map(series_replay, jobs):
            statuses[status] += 1
            rows.extend(batch)
    print(json.dumps(dict(series=statuses, all_games=summary(rows),
                          first=summary([r for r in rows if r["game"] == 1]),
                          later=summary([r for r in rows if r["game"] > 1]),
                          large_pool=summary([r for r in rows if r["size"] > 5])), indent=2))
    if not rows:
        raise SystemExit("No validated games")


if __name__ == "__main__":
    main()
