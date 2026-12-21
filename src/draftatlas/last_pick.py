"""Rank the last pick from a coach's eligible shortlist.

Run PYTHONPATH=src python -m draftatlas.last_pick OUTPUT request.json
OUTPUT contains processed/{team_game,player_game}.parquet.
Example request (replace the illustrative GRID string IDs):

{"as_of":"2026-12-01T00:00:00Z", "patch":"16.20",
 "blue_team":"01", "red_team":"02",
 "blue":{"p1":"1","p2":"2","p3":"3","p4":"4","p5":"5"},
 "red":{"p6":"6","p7":"7","p8":"8","p9":"9","p10":null},
 "bans":["11","12"], "candidates":["10","11","13"]}

Keys are players, values are champions. Supply patch-legal, role-compatible
candidates and all bans. For a replay set series_id to exclude that series.
Use a snapshot of completed series available before as_of. No end times
exist in team_game, so a start-time cutoff alone cannot detect ongoing games.
Scores are observational estimates, not causal effects or calibrated odds.
"""
import argparse
import json
from collections import Counter
from itertools import combinations, product
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from . import baseline
from .io import parquet


def _id(value):
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError("Use nonempty GRID string IDs without surrounding spaces")
    return value


def _validate(blue, red, blue_team, red_team, patch, bans, candidates):
    _id(patch)
    if _id(blue_team) == _id(red_team):
        raise ValueError("Teams must differ")
    if not all(isinstance(x, dict) and len(x) == 5 for x in (blue, red)):
        raise ValueError("Supply five players per side")
    if len({_id(p) for p in [*blue, *red]}) != 10:
        raise ValueError("Players must be distinct")
    if not all(isinstance(x, list) for x in (bans, candidates)):
        raise ValueError("bans and candidates must be lists")
    picks = [_id(c) for c in (*blue.values(), *red.values()) if c is not None]
    blocked = set(picks) | {_id(c) for c in bans}
    if len(picks) != 9 or len(blocked) != 9 + len(bans):
        raise ValueError("Expected nine unique picks, one null and disjoint unique bans")
    pool = sorted({_id(c) for c in candidates} - blocked)
    if not pool:
        raise ValueError("No eligible final picks")
    return pool


def _features(blue, red, blue_team, red_team, patch):
    # Scale sparse interactions down for stronger effective L2 shrinkage.
    x = {f"team:{blue_team}": 1, f"team:{red_team}": -1, f"patch:{patch}": 1}
    for roster, sign in ((blue, 1), (red, -1)):
        for player, champ in roster.items():
            x[f"champion:{champ}"] = sign
            x[f"player:{player}:{champ}"] = sign * .5
        for a, b in combinations(sorted(roster.values()), 2):
            x[f"ally:{a}:{b}"] = sign * .25
    for a, b in product(blue.values(), red.values()):
        # Reversing teams reverses the coefficient contribution.
        lo, hi = sorted((a, b))
        x[f"opponent:{lo}:{hi}"] = .2 if a == lo else -.2
    return x


class LastPick:
    """Fit once per historical cutoff, then score many drafts."""

    def __init__(self, teams, players, *, as_of, series_id=None):
        cutoff = pd.Timestamp(as_of)
        if pd.isna(cutoff) or cutoff.tzinfo is None:
            raise ValueError("as_of must include a timezone")
        past = teams.groupby("series_id").started_at.transform("max") < cutoff - pd.Timedelta(hours=6)
        if series_id is not None:
            past &= teams.series_id.ne(_id(series_id))
        games = baseline.oriented(teams.loc[past]).sort_values("game_key")
        if len(games) < 100 or games.won.nunique() != 2:
            raise ValueError("Need at least 100 past games and both outcomes")
        history = players.loc[players.game_key.isin(games.game_key)]
        rosters = {(key, team): dict(zip(group.player_id, group.champion_id))
                   for (key, team), group in history.groupby(["game_key", "team_id"])}
        rows = []
        for game in games.itertuples():
            blue = rosters.get((game.game_key, game.team_id_blue), {})
            red = rosters.get((game.game_key, game.team_id_red), {})
            if (len(set(blue) | set(red)) != 10 or len(blue) != 5 or len(red) != 5
                    or sorted(blue.values()) != sorted(game.champion_ids_blue)
                    or sorted(red.values()) != sorted(game.champion_ids_red)):
                raise ValueError(f"Inconsistent roster for {game.game_key}")
            rows.append(_features(blue, red, game.team_id_blue, game.team_id_red, game.patch))
        self.vector = DictVectorizer()
        matrix = baseline.liblinear_input(self.vector.fit_transform(rows))
        self.model = LogisticRegression(C=.25, solver="liblinear", max_iter=2000, random_state=42)
        self.model.fit(matrix, games.won)
        self.weights = dict(zip(self.vector.get_feature_names_out(), self.model.coef_[0]))
        self.counts = Counter(history.champion_id)
        self.comfort = Counter(zip(history.player_id, history.champion_id))
        self.games = len(games)
        self.patches = set(games.patch)

    def recommend(self, *, blue, red, blue_team, red_team, patch, bans, candidates, top_k=5):
        pool = _validate(blue, red, blue_team, red_team, patch, bans, candidates)
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        is_blue = None in blue.values()
        own = blue if is_blue else red
        player = next(p for p, c in own.items() if c is None)
        rows = []
        for champ in pool:
            filled = {**own, player: champ}
            rows.append(_features(filled if is_blue else blue, red if is_blue else filled,
                                  blue_team, red_team, patch))
        matrix = baseline.liblinear_input(self.vector.transform(rows))
        scores = self.model.predict_proba(matrix)[:, int(is_blue)]
        ranked = []
        # Only candidate-dependent terms. All other terms cancel between choices.
        fixed = {p: c for p, c in own.items() if c is not None}
        shared = _features(fixed if is_blue else blue, red if is_blue else fixed,
                           blue_team, red_team, patch)
        for champ, row, score in zip(pool, rows, scores):
            effects = dict.fromkeys(("champion", "player", "ally", "opponent"), 0.)
            for key, value in row.items():
                family = key.split(":", 1)[0]
                if family not in effects or key in shared:
                    continue
                effects[family] += (1 if is_blue else -1) * value * self.weights.get(key, 0.)
            ranked.append({"champion_id": champ, "win_probability": float(score),
                           "games": self.counts[champ], "player_games": self.comfort[player, champ],
                           "low_support": self.counts[champ] < 10, "log_odds_terms": effects})
        ranked.sort(key=lambda r: (-r["win_probability"], r["champion_id"]))
        return {"side": "blue" if is_blue else "red", "player_id": player,
                "training_games": self.games, "unseen_patch": patch not in self.patches,
                "eligible_count": len(pool), "recommendations": ranked[:top_k]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    model = LastPick(parquet(args.output, "team_game"), parquet(args.output, "player_game"),
                     as_of=request.pop("as_of"), series_id=request.pop("series_id", None))
    print(json.dumps(model.recommend(**request), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
