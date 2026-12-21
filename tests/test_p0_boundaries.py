import pandas as pd
import pytest
from collections import Counter

from draftatlas import ban_model, series_plan
from draftatlas.full_draft import schedule


def test_ban_training_boundary():
    t = pd.Timestamp("2026-01-02", tz="UTC")
    def roster(*times):
        return pd.DataFrame({"started_at": times})
    groups = {"held": roster(t, t + pd.Timedelta(hours=2))}
    freeze = ban_model.training_boundary(groups, {"held"})
    assert ban_model.training_eligible(roster(t - pd.Timedelta(hours=7)), freeze)
    assert not ban_model.training_eligible(roster(t - pd.Timedelta(hours=6)), freeze)
    assert not ban_model.training_eligible(roster(t - pd.Timedelta(days=1), t), freeze)


def test_ban_prefix_features_ignore_future_actions():
    h = ban_model.History()
    teams = ["a", "b"]
    players = [[str(i) for i in range(5)], [str(i) for i in range(5, 10)]]
    draft = [str(i) for i in range(20)]
    altered = draft[:1] + list(reversed(draft[1:]))
    pool = ["21", "22"]
    assert h.features("1", teams, players, "blue", draft[:1], Counter(), pool) == h.features(
        "1", teams, players, "blue", altered[:1], Counter(), pool)


def test_bo5_rejects_missing_first_game():
    actions = pd.DataFrame({"game_number": [2]})
    with pytest.raises(ValueError, match="nonconsecutive"):
        series_plan.replay_one(None, None, None, actions, 1)


def test_fearless_only_prior_picks_are_locked():
    actions = [str(i) for i in range(20)]
    game = dict(teams=["a", "b"], first="blue", actions=actions, winner="a")
    score, locks, bans = series_plan.previous(["a", "b"], [game])
    assert score == Counter(a=1)
    assert locks == {c for c, (_, kind) in zip(actions, schedule("blue")) if kind == "pick"}
    assert sum(bans.values()) == 10
