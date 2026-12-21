"""Context-aware final pick, preserving the original CLI for comparisons.

PYTHONPATH=src python -m draftatlas.context_pick recommend request.json
PYTHONPATH=src python -m draftatlas.context_pick evaluate

Use last_pick request format with a coach-approved role/patch shortlist.
Use a snapshot of completed series only. Tactical tags below are editable
heuristics, separate from the project's reviewed annotation pipeline.
"""
import argparse
from collections import Counter
import json
from math import log1p
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from . import baseline
from .calibration import calibration_report
from .config import Paths
from .io import parquet
from .last_pick import _features, _validate

# Conservative lists of common providers. Missing tags mean no credit.
# Review these coaching assumptions for the event before using them live.
TAGS = {
    "frontline": "Alistar|Amumu|Braum|Cho'Gath|Dr. Mundo|Galio|Gragas|K'Sante|Leona|Malphite|Maokai|Nautilus|Ornn|Poppy|Rammus|Rell|Sejuani|Shen|Sion|Skarner|Tahm Kench|Zac",
    "initiation": "Alistar|Amumu|Annie|Ashe|Diana|Galio|Gnar|Gragas|Hecarim|Jarvan IV|Kennen|Leona|Lissandra|Malphite|Maokai|Nautilus|Neeko|Ornn|Rakan|Rell|Sejuani|Sion|Vi|Wukong|Zac",
    "waveclear": "Anivia|Azir|Aurelion Sol|Caitlyn|Gangplank|Hwei|Lissandra|Lux|Malzahar|Orianna|Ryze|Seraphine|Sivir|Smolder|Syndra|Taliyah|Viktor|Xerath|Ziggs",
    "peel": "Alistar|Anivia|Braum|Galio|Ivern|Janna|Karma|Lulu|Milio|Morgana|Nami|Poppy|Renata Glasc|Shen|Tahm Kench|Taric|Thresh|Zilean",
    "sustained": "Aphelios|Ashe|Azir|Caitlyn|Cassiopeia|Draven|Fiora|Gwen|Jax|Jinx|Kai'Sa|Kalista|Kayle|Kindred|Kog'Maw|Lucian|Master Yi|Ryze|Tristana|Twitch|Vayne|Xayah|Yasuo|Yone|Yunara|Zeri",
}
TRAITS = {k: set(v.split("|")) for k, v in TAGS.items()}
GROUPS = ("comfort", "meta", "composition")


class History:
    def __init__(self):
        self.n, self.w, self.names = Counter(), Counter(), {}

    def observe(self, game):
        for side, sign in (("blue", 1), ("red", -1)):
            for player, champ in game[side].items():
                for key in (player, (player, champ), (game["patch"], champ, "patch"), ("all", champ)):
                    self.n[key] += 1
                    self.w[key] += int(game["won"] == (sign == 1))

    def side(self, roster, patch):
        x = Counter()
        names = [self.names.get(c) for c in roster.values()]
        for player, champ in roster.items():
            pc = (player, champ)
            n = self.n[pc]
            x["comfort:experience"] += log1p(n) / 3
            x["comfort:share"] += n / (self.n[player] + 10)
            player_rate = (self.w[player] + 5) / (self.n[player] + 10)
            x["comfort:form"] += (self.w[pc] - player_rate * n) / (n + 10)
            overall, current = ("all", champ), (patch, champ, "patch")
            prior = (self.w[overall] + 10) / (self.n[overall] + 20)
            # Shrink patch deviations toward zero for rare champions.
            x["meta:form"] += (self.w[current] - self.n[current] * prior) / (self.n[current] + 20)
            x["meta:presence"] += log1p(self.n[current]) / 4
        for tag, providers in TRAITS.items():
            count = sum(name in providers for name in names)
            x["composition:" + tag] = int(count > 0)
            x["composition:extra_" + tag] = max(count - 1, 0) / 2
        return x

    def features(self, game):
        b, r, patch = game["blue"], game["red"], game["patch"]
        x = _features(b, r, game["blue_team"], game["red_team"], patch)
        left, right = self.side(b, patch), self.side(r, patch)
        x.update({k: left[k] - right[k] for k in left.keys() | right.keys()})
        return x


def records(teams, players):
    rosters = {(k, team): dict(zip(g.player_id, g.champion_id))
               for (k, team), g in players.groupby(["game_key", "team_id"])}
    for row in baseline.oriented(teams).itertuples():
        game = dict(patch=row.patch, won=row.won, series=row.series_id, time=row.started_at)
        for side in ("blue", "red"):
            team = getattr(row, "team_id_" + side)
            roster = rosters[row.game_key, team]
            if len(roster) != 5 or sorted(roster.values()) != sorted(getattr(row, "champion_ids_" + side)):
                raise ValueError("Roster and team tables disagree")
            game[side], game[side + "_team"] = roster, team
        yield game


class ContextPick:
    def __init__(self, teams, players, *, as_of, series_id=None):
        as_of = pd.Timestamp(as_of)
        if as_of.tzinfo is None:
            raise ValueError("Specify a timezone")
        # started_at is a start-time proxy, not a completion timestamp.
        cutoff = as_of - pd.Timedelta(hours=6)
        ends = teams.groupby("series_id").started_at.max()
        ids = ends.index[(ends < cutoff) & (ends.index != series_id)]
        past = teams.loc[teams.series_id.isin(ids)]
        ps = players.loc[players.game_key.isin(past.game_key)]
        h = self.history = History()
        h.names = (ps.dropna(subset=["champion_name"]).sort_values("started_at")
                   .drop_duplicates("champion_id", keep="last").set_index("champion_id").champion_name.to_dict())
        games = sorted(records(past, ps), key=lambda g: g["time"])
        if len(games) < 100 or len({g["won"] for g in games}) < 2:
            raise ValueError("Need 100 historical games and both outcomes")
        # Freeze statistics before the series starts, even for later games.
        starts = past.groupby("series_id").started_at.min()
        pending = sorted(games, key=lambda g: ends[g["series"]], reverse=True)
        self.rows = []
        for game in sorted(games, key=lambda g: starts[g["series"]]):
            while pending and ends[pending[-1]["series"]] < starts[game["series"]] - pd.Timedelta(hours=6):
                h.observe(pending.pop())
            self.rows.append((h.features(game), game["won"]))
        while pending:
            h.observe(pending.pop())
        self.patches = set(past.patch)
        self.fit(GROUPS)

    def fit(self, groups, strength=.05):
        self.vector = DictVectorizer()
        rows = [{k: v for k, v in x.items() if k.split(":")[0] not in GROUPS or k.split(":")[0] in groups}
                for x, _ in self.rows]
        matrix = baseline.liblinear_input(self.vector.fit_transform(rows))
        self.model = LogisticRegression(C=strength, solver="liblinear", max_iter=2000, random_state=42)
        self.model.fit(matrix, [y for _, y in self.rows])
        self.weights = dict(zip(self.vector.get_feature_names_out(), self.model.coef_[0]))

    def predict(self, rows):
        return self.model.predict_proba(baseline.liblinear_input(self.vector.transform(rows)))[:, 1]

    def recommend(self, *, blue, red, blue_team, red_team, patch, bans, candidates, top_k=5):
        pool = _validate(blue, red, blue_team, red_team, patch, bans, candidates)
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be positive")
        side = "blue" if None in blue.values() else "red"
        own = blue if side == "blue" else red
        player = next(p for p, c in own.items() if c is None)
        game = dict(blue=blue, red=red, blue_team=blue_team, red_team=red_team, patch=patch)
        h = self.history
        fixed = {p: c for p, c in own.items() if c is not None}
        base = h.features({**game, side: fixed})
        rows = [h.features({**game, side: {**own, player: c}}) for c in pool]
        output = []
        for c, x, prob in zip(pool, rows, self.predict(rows)):
            effects = Counter()
            for key, v in x.items():
                effects[key.split(":")[0]] += float((v - base.get(key, 0)) * self.weights.get(key, 0))
            if side == "red":
                prob = 1 - prob
                effects = {k: -v for k, v in effects.items()}
            covered = [k for k, providers in TRAITS.items() if h.names.get(c) in providers
                       and not any(h.names.get(other) in providers for other in fixed.values())]
            n = h.n[patch, c, "patch"]
            output.append(dict(champion_id=c, name=h.names.get(c, c), win_probability=float(prob),
                               games=h.n["all", c], player_games=h.n[player, c], patch_games=n,
                               low_support=n < 10 or h.n[player, c] < 3,
                               fills=covered, log_odds_terms=dict(effects)))
        output.sort(key=lambda r: (-r["win_probability"], r["champion_id"]))
        return dict(side=side, player_id=player, training_games=len(self.rows), eligible_count=len(pool),
                    unseen_patch=patch not in self.patches, recommendations=output[:top_k])


def evaluate(teams, players):
    scores = {}
    for fold, train, test, _ in baseline.splits(baseline.oriented(teams)):
        if len(train) < 100 or train.won.nunique() < 2:
            continue
        model = ContextPick(teams.loc[teams.game_key.isin(train.game_key)], players,
                            as_of=test.started_at.min())
        held = list(records(teams.loc[teams.game_key.isin(test.game_key)], players))
        rows = [model.history.features(g) for g in held]
        for label, groups, strength in [("v1", (), .25), ("shrinkage", (), .05),
                                        ("comfort", GROUPS[:1], .05), ("comfort_meta", GROUPS[:2], .05),
                                        ("full", GROUPS, .05)]:
            model.fit(groups, strength)
            scores.setdefault(label, []).extend(zip([g["won"] for g in held], model.predict(rows)))
    result = {}
    for label, pairs in scores.items():
        y, p = zip(*pairs)
        result[label] = calibration_report(y, p)
    if not result:
        raise ValueError("Insufficient history for evaluation")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["recommend", "evaluate"])
    parser.add_argument("request", type=Path, nargs="?")
    args = parser.parse_args()
    if (args.mode == "recommend") != (args.request is not None):
        parser.error("Provide request.json only for recommend")
    teams, players = (parquet(Paths.load().output, name) for name in ("team_game", "player_game"))
    if args.mode == "evaluate":
        output = evaluate(teams, players)
    else:
        state = json.loads(args.request.read_text(encoding="utf8"))
        model = ContextPick(teams, players, as_of=state.pop("as_of"), series_id=state.pop("series_id", None))
        output = model.recommend(**state)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
