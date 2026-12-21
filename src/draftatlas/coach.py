"""Last pick from local DraftAtlas data. Run from the repository root.

PYTHONPATH=src python -m draftatlas.coach demo
PYTHONPATH=src python -m draftatlas.coach evaluate
PYTHONPATH=src python -m draftatlas.coach recommend request.json

Set STL_DATA_DIR to the authorized starter clone. If processed tables are
absent, use the existing cleaning pipeline. Keep all output team-local.
See last_pick.py for request JSON. Omit candidates for the observed patch
pool. Add role (e.g. SUPPORT) to require verified past play at that role.
Without role evidence the automatic pool is unrestricted by lane. Always
supply actual bans and use a tournament-approved shortlist when available.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from . import baseline, clean
from .config import Paths, ROLES
from .io import parquet
from .last_pick import LastPick, _features


def recommend(teams, players, *, as_of, series_id=None, role=None, **state):
    model = LastPick(teams, players, as_of=as_of, series_id=series_id)
    # Mirror the model cutoff before looking up names or deriving the pool.
    mask = teams.groupby("series_id").started_at.transform("max") < pd.Timestamp(as_of)
    if series_id is not None:
        mask &= teams.series_id.ne(series_id)
    past = players.loc[players.game_key.isin(teams.loc[mask, "game_key"])]
    patch = past.loc[past.patch.eq(state["patch"])]
    pool = state.get("candidates")
    source = "coach shortlist"
    if pool is None:
        source = "observed on patch"
        pool = sorted(patch.champion_id.unique())
        if not pool:
            raise ValueError("Unseen patch. Supply eligible candidates explicitly.")
    if role is not None:
        if role not in ROLES or not isinstance(pool, list):
            raise ValueError("Expected a valid role and candidate list")
        verified = past.loc[past.role_verified & ~past.role_conflict & past.role.eq(role)]
        allowed = set(verified.champion_id)
        pool = [c for c in pool if c in allowed]
        if not pool:
            raise ValueError("No verified candidates. Check role enrichment or supply a coach shortlist without role.")
    state["candidates"] = pool
    result = model.recommend(**state)
    names = (past.dropna(subset=["champion_name"]).sort_values("started_at")
             .drop_duplicates("champion_id", keep="last").set_index("champion_id").champion_name.to_dict())
    counts = patch.champion_id.value_counts()
    for row in result["recommendations"]:
        champ = row["champion_id"]
        row["name"] = names.get(champ, champ)
        row["patch_games"] = int(counts.get(champ, 0))
        row["unseen_for_player"] = row["player_games"] == 0
    return dict(result, pool_source=source, verified_role=role)


def demo(teams, players):
    """Hide one red player in a historical Game 1. Pick order is unknown."""
    game = teams.loc[teams.game_number.eq(1)].sort_values(["started_at", "game_key"]).iloc[-1]
    rows = players.loc[players.game_key.eq(game.game_key)].sort_values("player_id")
    state = dict(as_of=game.started_at.isoformat(), series_id=game.series_id, patch=game.patch, bans=[])
    for side in ("blue", "red"):
        group = rows.loc[rows.side.eq(side)]
        state[side + "_team"] = group.team_id.iloc[0]
        state[side] = dict(zip(group.player_id, group.champion_id))
    state["red"][max(state["red"])] = None
    return {"mode": "masked Game 1 example, no historical bans or pick order assumed",
            "request": state, "result": recommend(teams, players, **state)}


def evaluate(teams, players):
    """Compare actual completed lineups on identical held-out series."""
    games = baseline.oriented(teams)
    reference = baseline.fit(teams)[0].set_index("game_key")
    rosters = {(key, team): dict(zip(g.player_id, g.champion_id))
               for (key, team), g in players.groupby(["game_key", "team_id"])}
    results = []

    def metrics(frame):
        return {label: {"log_loss": float(log_loss(frame.won, frame[label], labels=[False, True])),
                        "brier": float(brier_score_loss(frame.won, frame[label]))}
                for label in ("constant", "baseline", "last_pick")}

    for fold, train, test, _ in baseline.splits(games):
        if len(train) < 100 or train.won.nunique() < 2:
            continue
        subset = teams.loc[teams.game_key.isin(train.game_key)]
        model = LastPick(subset, players, as_of=test.started_at.min())
        rows = [_features(rosters[g.game_key, g.team_id_blue], rosters[g.game_key, g.team_id_red],
                          g.team_id_blue, g.team_id_red, g.patch) for g in test.itertuples()]
        matrix = baseline.liblinear_input(model.vector.transform(rows))
        held = reference.loc[test.game_key]
        results.append(pd.DataFrame(dict(fold=fold, won=test.won.to_numpy(),
                                         constant=held.p_constant.to_numpy(), baseline=held.p_blue.to_numpy(),
                                         last_pick=model.model.predict_proba(matrix)[:, 1])))
    if not results:
        raise ValueError("No eligible folds with enough training history")
    return {"target": "blue win on observed lineups, not counterfactual pick quality",
            "scored_games": sum(map(len, results)), "overall": metrics(pd.concat(results)),
            "folds": [dict(fold=int(f.fold.iloc[0]), games=len(f), **metrics(f)) for f in results]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["recommend", "evaluate", "demo"])
    parser.add_argument("request", type=Path, nargs="?")
    args = parser.parse_args()
    if (args.mode == "recommend") != (args.request is not None):
        parser.error("Only recommend takes a required request.json")
    paths = Paths.load()
    if not any((paths.output / "processed" / f"{name}.parquet").exists()
               for name in ("team_game", "player_game")):
        paths.guard()
        clean.run(paths)
    teams, players = (parquet(paths.output, name) for name in ("team_game", "player_game"))
    if args.mode == "recommend":
        result = recommend(teams, players, **json.loads(args.request.read_text(encoding="utf-8")))
    else:
        result = (demo if args.mode == "demo" else evaluate)(teams, players)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
