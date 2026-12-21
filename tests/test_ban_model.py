"""V5 behavior checks, synthetic data only."""
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from draftatlas.ban_model import History, earlier, fit, recommend, schedule, standard


def test_history_and_phase():
    h = History()
    teams = ["a", "b"]
    picks = list(map(str, range(20)))
    h.observe("p", teams, "red", picks)
    assert h.count["target", "a", "0"] == h.count["team", "b", "0"] == 1
    assert h.count["phase", 1, "12"] == 1
    assert h.count["ban", "6"] == 0
    bans, locks = earlier(teams, [dict(first="red", actions=picks)])
    assert bans["b", "0"] == 1 and "6" in locks and "0" not in locks
    assert len(locks) == 10


def test_order_guard():
    frame = pd.DataFrame([dict(game_key="g", team_id=t, action_type=k, action_order=i, champion_id=str(i))
                          for i, (t, k) in enumerate(schedule("red"))])
    assert standard(frame)
    assert not standard(frame.iloc[1:])
    frame.loc[2, "team_id"] = 0
    assert not standard(frame)


def test_legal_and_frozen():
    h = History()
    h.champs.update(map(str, range(40)))
    state = dict(as_of="2026-01-01T00:00Z", actions=["0", "1"], patch="p", first="red",
                 blue_team="a", red_team="b", blue_players=list("abcde"), red_players=list("fghij"),
                 prior_picks=["2", "3"])
    before = h.count.copy()
    features = h.features("p", ["a","b"], [list("abcde"),list("fghij")], "red", [], Counter(), ["4"])
    clf = fit(features * 100, [False, True] * 50)
    result = recommend(clf, h, state)
    assert result["side"] == "red" and result["step"] == 3
    assert all(r["champion_id"] not in {"0", "1", "2", "3"} and np.isfinite(r["ban_score"])
               for r in result["recommendations"])
    assert h.count == before
    with pytest.raises(ValueError):
        recommend(clf, h, dict(state, actions=["3"]))
