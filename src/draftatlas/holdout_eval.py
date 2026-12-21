"""Frozen-protocol holdout evaluation. Reports stay local under STL_OUTPUT_DIR.

Split rules (note/holdout_validation_plan.md, section 3):
- held window: series whose first game starts in [test-start, test-end);
- frozen training: behaviour models (fit_ordered, ban model) see only series whose
  last game started before held.min() - 6h, where held.min() is the start of the
  FIRST HELD SERIES, not --test-start. This is the p4_audit.main rule, kept on
  purpose; series that end between test-start - 6h and held.min() - 6h are in
  training, but none of them is a held series;
- per-series history: each held series sees series whose last game started before
  its own start - 6h, never itself (dual_pick.past / p3_audit.release).

The evaluation loop follows p4_audit.main with these changes: the window comes from
--test-start/--test-end, held series with an invalid feed are skipped and counted
(their roster still enters later history, their draft actions do not), and every
decision also records two baselines and the legal pool size:
- popularity: picks ranked by patch pick count, then total pick count; bans by patch
  ban count, then total ban count (rolling history before the series);
- player (picks only): for the acting team's players not yet holding a champion in
  the real prefix, each candidate takes the largest personal play count among them;
  ties by patch pick count, total pick count.
Model weights and hyperparameters are not changed here.
"""
import argparse
from copy import deepcopy
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from . import replay, ban_model
from .dual_pick import DualPick, past
from .full_draft import Draft, SIDES, schedule
from .p3_audit import fit_ordered, hybrid, legal_pool, release
from .p4_coach import recommend, cluster_interval

GAP = pd.Timedelta(hours=6)
MODES = ("prediction", "strategy", "candidate")
PHASES = {"1-6": range(0, 6), "7-12": range(6, 12), "13-16": range(12, 16), "17-20": range(16, 20)}
PRIMARY = dict(method="candidate", baseline="popularity", kind="overall", metric="top5")


def series_starts(players):
    return players.groupby("series_id").started_at.min().sort_values(kind="stable")


def held_window(players, start, end):
    index = series_starts(players)
    return index[(index >= start) & (index < end)]


def development_window(players, latest=50):
    """The latest series every replay/audit script defaults to (`tail(latest)`)."""
    return series_starts(players).tail(latest)


def frozen_train(players, held):
    return past(players, held.min() - GAP)


def series_history(players, held, sid):
    return past(players, held[sid] - GAP, sid)


def check_split(players, held, latest=50):
    """Refuse an empty window or one that touches the development series."""
    if held.empty:
        raise ValueError("Empty holdout window")
    overlap = set(held.index) & set(development_window(players, latest).index)
    if overlap:
        raise ValueError(f"Holdout window overlaps {len(overlap)} development series")


class Skip(Exception):
    """A held series whose feed cannot be scored."""


def position(order, target):
    return next((j for j, c in enumerate(order[:5], 1) if c == target), 6)


def popularity_order(history, patch, kind, pool):
    if kind == "pick":
        key = lambda c: (-history.count["picked", patch, c], -history.count["pick", c], c)
    else:
        key = lambda c: (-history.count["patch", patch, c], -history.count["ban", c], c)
    return sorted(pool, key=key)


def player_order(history, patch, free, pool):
    return sorted(pool, key=lambda c: (-max((history.players[p, c] for p in free), default=0),
                                       -history.count["picked", patch, c], -history.count["pick", c], c))


def score_series(sid, start, group, frame, models, ban, history, frozen, samples):
    if frame is None:
        raise Skip("invalid_feed")
    if set(frame.game_key) != set(group.game_key):
        raise Skip("incomplete_series")
    drafts_models = [DualPick(replay.teams, replay.players, as_of=start, series_id=sid, choice=c) for c in models]
    rows, observed, locks, previous = [], [], set(), []
    for number, g in frame.groupby("game_number", sort=True):
        if number != len(previous) + 1:
            raise Skip("missing_prior_game")
        g = g.sort_values("action_order")
        roster = group[group.game_key == g.game_key.iloc[0]]
        ts = [roster.loc[roster.side == s, "team_id"].iloc[0] for s in SIDES]
        first = SIDES[ts.index(g.team_id.iloc[0])]
        patch = roster.patch.iloc[0]
        lineups = [roster.loc[roster.side == s, "player_id"].tolist() for s in SIDES]
        owner = [dict(zip(roster.loc[roster.side == s, "champion_id"], roster.loc[roster.side == s, "player_id"]))
                 for s in SIDES]
        kwargs = dict(patch=patch, first=first, prior_picks=locks,
                      **{s + "_team": ts[i] for i, s in enumerate(SIDES)},
                      **{s + "_players": lineups[i] for i, s in enumerate(SIDES)})
        drafts = [Draft(m, **kwargs) for m in drafts_models]
        bans, _ = ban_model.earlier(ts, previous)
        prefix = []
        for i, row in enumerate(g.itertuples()):
            actor, kind = schedule(first)[i]
            if row.team_id != ts[actor] or row.action_type != kind:
                raise Skip("unexpected_order")
            seed = 42 + i
            old = hybrid(drafts[0], prefix, ban, frozen, bans, first, samples, seed)
            phase = drafts[1 + int(i >= 16)]
            ranks = {mode: position([r["champion_id"] for r in
                                     recommend(drafts[0], phase, prefix, ban, history, bans, first,
                                               samples, seed, mode=mode)["recommendations"]], row.champion_id)
                     for mode in MODES}
            pool = legal_pool(drafts[0].champs, prefix, drafts[0].locked)
            ranks["popularity"] = position(popularity_order(history, patch, kind, pool), row.champion_id)
            if kind == "pick":
                taken = {owner[actor].get(c) for c, (t, k) in zip(prefix, drafts[0].steps) if (t, k) == (actor, "pick")}
                free = [p for p in lineups[actor] if p not in taken]
                ranks["player"] = position(player_order(history, patch, free, pool), row.champion_id)
            else:
                ranks["player"] = None
            rows.append(dict(id=(str(sid), str(row.game_key), i), series_id=str(sid), game_number=int(number),
                             step=i + 1, kind=kind, before=position([r["champion_id"] for r in old], row.champion_id),
                             ranks=ranks, pool_size=len(pool), in_pool=row.champion_id in pool))
            prefix.append(row.champion_id)
        previous.append(dict(first=first, teams=ts, actions=prefix))
        locks.update(g.loc[g.action_type == "pick", "champion_id"])
        observed.append((patch, ts, first, prefix))
    return rows, observed


def hit_rates(rows, method):
    out = {}
    for kind in ("overall", "pick", "ban"):
        subset = [r for r in rows if (kind == "overall" or r["kind"] == kind)]
        if method == "player":
            subset = [r for r in subset if r["kind"] == "pick"]
            if kind == "overall":
                continue
        if not subset:
            continue
        rank = (lambda r: r["before"]) if method == "before" else (lambda r: r["ranks"][method])
        out[kind] = dict(n=len(subset), **{f"top{k}": 100 * sum(rank(r) <= k for r in subset) / len(subset)
                                           for k in (1, 3, 5)})
        if kind == "overall" or method == "player":
            out[kind]["by_phase"] = {
                name: {f"top{k}": 100 * sum(rank(r) <= k for r in part) / len(part) for k in (1, 3, 5)} | {"n": len(part)}
                for name, steps in PHASES.items() if (part := [r for r in subset if r["step"] - 1 in steps])}
    return out


def random_rates(rows):
    out = {}
    for kind in ("overall", "pick", "ban"):
        subset = [r for r in rows if (kind == "overall" or r["kind"] == kind) and r["pool_size"]]
        if subset:
            out[kind] = {f"top{k}": 100 * float(np.mean([min(k, r["pool_size"]) / r["pool_size"] for r in subset]))
                         for k in (1, 3, 5)}
    return out


def paired(rows, method, baseline, kind):
    """Top-5 difference method - baseline, paired series-cluster bootstrap (p4_coach.cluster_interval)."""
    def base(r):
        return r["before"] if baseline == "before" else r["ranks"][baseline]
    subset = [dict(r, before=base(r)) for r in rows
              if (kind == "overall" or r["kind"] == kind) and base(r) is not None and r["ranks"][method] is not None]
    return cluster_interval(subset, method, "overall")


def summarize(rows):
    methods = (*MODES, "before", "popularity", "player")
    comparisons = {}
    for method in MODES:
        for baseline in ("popularity", "before"):
            for kind in ("overall", "pick", "ban"):
                comparisons[f"{method}_vs_{baseline}_{kind}"] = paired(rows, method, baseline, kind)
        comparisons[f"{method}_vs_player_pick"] = paired(rows, method, "player", "pick")
    return dict(hit_rates={m: hit_rates(rows, m) for m in methods}, random=random_rates(rows),
                comparisons=comparisons)


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], text=True, capture_output=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src"], text=True, capture_output=True).stdout
    return dict(commit=head, src_uncommitted=dirty.splitlines())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test-start", help="UTC, inclusive")
    p.add_argument("--test-end", help="UTC, exclusive")
    p.add_argument("--dev-window", action="store_true",
                   help="Score the latest --latest development series instead of a holdout window. Bypasses the "
                        "overlap check on purpose, for a same-protocol dev comparison only; writes reports/holdout_dev/")
    p.add_argument("--latest", type=int, default=50, help="Development window size (with --dev-window only)")
    p.add_argument("--train", type=int, default=80)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--max-series", type=int, help="Score only the first N held series (timing runs)")
    p.add_argument("--skip-tests", action="store_true", help="Skip the pre-flight unit tests")
    a = p.parse_args()
    if min(a.train, a.samples, a.latest, a.max_series or 1) < 1:
        p.error("Positive counts required")
    if a.dev_window == bool(a.test_start or a.test_end) or (not a.dev_window and not (a.test_start and a.test_end)):
        p.error("Give either --test-start and --test-end, or --dev-window alone")
    if not a.skip_tests:
        # real_data tests are excluded: the roles gate needs reviewed evidence the holdout path does not use.
        subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q", "-m", "not real_data"], check=True)
    replay.init()
    players, teams = replay.players, replay.teams
    if a.dev_window:
        window = development_window(players, a.latest)  # overlap check deliberately bypassed
    else:
        window = held_window(players, pd.Timestamp(a.test_start, tz="UTC"), pd.Timestamp(a.test_end, tz="UTC"))
        check_split(players, window)
    held = window.head(a.max_series) if a.max_series else window

    clock = time.perf_counter()
    train = frozen_train(players, window)
    ids = train.groupby("series_id").started_at.min().sort_values().tail(a.train).index
    frames = {sid: f for sid in ids if (f := ban_model.load_feed(sid)) is not None}
    if not frames:
        raise ValueError("No valid training feeds")
    choice = fit_ordered(train, frames)
    phases = [fit_ordered(train, frames, phase=i) for i in range(2)]
    ban, history, advance = ban_model.walk(train, pd.concat(list(frames.values())), list(frames), set())
    advance(window.min())
    frozen = deepcopy(history)
    train_seconds = time.perf_counter() - clock

    clock = time.perf_counter()
    pending, rows, skipped, seconds = [], [], {}, []
    for sid in held.index:
        tick = time.perf_counter()
        pending = release(history, pending, held[sid])
        group = players[players.series_id == sid]
        note = ""
        try:
            result, observed = score_series(sid, held[sid], group, ban_model.load_feed(sid),
                                            (choice, *phases), ban, history, frozen, a.samples)
            rows.extend(result)
        except Skip as exc:
            skipped.setdefault(str(exc), []).append(str(sid))
            observed, note = [], f" skipped: {exc}"  # roster enters history, draft actions do not
        pending.append((group.started_at.max(), group, observed))
        seconds.append(time.perf_counter() - tick)
        print(f"Series {len(seconds)}/{len(held)} {sid}: {seconds[-1]:.1f}s{note}", flush=True)
    eval_seconds = time.perf_counter() - clock
    scored = len({r["series_id"] for r in rows})

    result = dict(
        settings=vars(a), code=git_state(), primary_comparison=PRIMARY,
        window_type="development (--dev-window: overlap check bypassed; NOT a holdout result)"
                    if a.dev_window else "holdout",
        window=dict(test_start=a.test_start or str(window.min()), test_end=a.test_end or str(window.max()),
                    series_in_window=len(window),
                    series_attempted=len(held), series_scored=scored,
                    games_scored=len({r["id"][1] for r in rows}), decisions=len(rows),
                    first_held_start=str(window.min()), frozen_training_cutoff=str(window.min() - GAP),
                    frozen_training_series=int(train.series_id.nunique()), training_feeds=len(frames)),
        skipped={k: dict(count=len(v), series=v) for k, v in skipped.items()},
        timing=dict(train_seconds=round(train_seconds, 1), eval_seconds=round(eval_seconds, 1),
                    seconds_per_series=round(eval_seconds / max(len(held), 1), 1)),
        **(summarize(rows) if scored >= 2 else dict(note="Fewer than two scored series; no summary")),
        notes=[
            "Frozen training cutoff = first held series start - 6h (p4_audit rule), not test-start - 6h.",
            "Top-k denominators are all scored decisions; an actual action outside the legal pool counts as a miss.",
            "Ranks above 5 are stored as 6. Teacher forcing: each step is predicted from the real prefix.",
            "Only candidate_vs_popularity_overall top5 is pre-specified; every other comparison is exploratory.",
            "Not a prospective test; the win model's C may have been chosen on folds covering this window.",
        ])
    if a.dev_window:
        result["notes"].insert(0, "DEVELOPMENT WINDOW: these series were used for model selection; "
                                  "results are optimistic and only for same-protocol comparison with the holdout.")
    out = replay.paths.output / "reports" / ("holdout_dev" if a.dev_window else "holdout")
    out.mkdir(parents=True, exist_ok=True)
    (out / "decisions.json").write_text(json.dumps(rows))
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("window_type", "window", "skipped", "timing")}, indent=2))


if __name__ == "__main__":
    main()
