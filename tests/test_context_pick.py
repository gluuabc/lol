from math import log

import pandas as pd
import pytest

from draftatlas.context_pick import ContextPick, History
from test_last_pick import CUTOFF, draft, training


def example(side):
    teams, players = training(side)
    players["started_at"] = players.game_key.map(teams.groupby("game_key").started_at.first())
    players["champion_name"] = players.champion_id.map({"10": "Anivia", "11": "Akali"})
    return teams, players


@pytest.mark.parametrize("side", ["blue", "red"])
def test_terms_explain_rank(side):
    model = ContextPick(*example(side), as_of=CUTOFF)
    result = model.recommend(**draft(side))
    first, second = result["recommendations"]
    assert first["champion_id"] == "10" and "waveclear" in first["fills"]
    assert first["patch_games"] == first["player_games"] == 60
    def logit(row):
        p = row["win_probability"]
        return log(p / (1 - p))
    assert logit(first) - logit(second) == pytest.approx(
        sum(first["log_odds_terms"].values()) - sum(second["log_odds_terms"].values()))


def test_series_frozen_and_patch_fallback():
    teams, players = example("blue")
    teams.loc[teams.game_key == "119", "started_at"] = pd.Timestamp(CUTOFF)
    m = ContextPick(teams, players, as_of=CUTOFF, series_id="0")
    assert len(m.rows) == 116
    for x, _ in m.rows[:2]:
        assert x["comfort:experience"] == x["meta:form"] == 0
    result = m.recommend(**dict(draft("blue"), patch="new"))
    assert result["unseen_patch"]
    assert all(r["log_odds_terms"]["meta"] == 0 for r in result["recommendations"])


def test_role_redundancy():
    h = History()
    h.names.update(a="Karma", b="Anivia")
    one = h.side({"1": "a"}, "1")
    two = h.side({"1": "a", "2": "b"}, "1")
    assert one["composition:peel"] == two["composition:peel"] == 1
    assert two["composition:extra_peel"] > one["composition:extra_peel"]
    assert two["composition:waveclear"] > one["composition:waveclear"]
